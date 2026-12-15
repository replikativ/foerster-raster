(require '[foerster-raster.numerical.ordered-ladder]
         '[foerster-raster.numerical.ordered :as adapter]
         '[org.replikativ.foerster.analysis :as a]
         '[org.replikativ.foerster.ordered.complete :as complete]
         '[org.replikativ.foerster.dist :as d]
         '[org.replikativ.foerster.effects :refer [sample observe]]
         '[raster.ad.reverse :as rev] '[clojure.data.json :as json])
(def linear
  (a/model [xs ys]
           (let [a (sample (d/normal 0 1) :id :a) b (sample (d/normal 0 1) :id :b)]
             (loop [i 0]
               (when (< i (count xs))
                 (observe (d/normal (+ a (* b (nth xs i))) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i)))) a)))
(def models (assoc comparison.ladder/models "linear" linear))
(def inputs (into {"linear" [[-2.0 -0.5 0.0 1.0 3.0] [0.3 -0.1 0.2 0.7 0.1]]}
                  (for [{:keys [name args level]} (comparison.ladder-inputs/read-cases "target/ordered-inputs.json")
                        :when (= level (if (= name "golf") "large" "small"))] [name args])))

(defn segments [m]
  (:segments (complete/plan (apply a/application (models m) (inputs m)))))

(defn resize [segments n]
  (update segments (dec (count segments))
          (fn [s] (assoc s :size n :columns (mapv #(double-array (take n (cycle %))) (:columns s))))))

(defn measure [f q n]
  (let [^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        reps (max 1 (quot 50000 n))
        batch (fn [] (let [before (.getCurrentThreadAllocatedBytes bean) t (System/nanoTime)]
                       (dotimes [_ reps] (f q))
                       [(/ (- (System/nanoTime) t) 1000.0 reps) (quot (- (.getCurrentThreadAllocatedBytes bean) before) reps)]))]
    (dotimes [_ (if (= n 100) 20000 12)] (f q))
    (nth (sort-by first (repeatedly 45 batch)) 22)))

(defn run [m variant compile!]
  (let [s (segments m) _ (assert (= (count (last (inputs m))) (:size (peek s))))
        bound (compile! s)
        q (double-array (if (= m "decay") [0.2] [0.2 -0.1]))]
    (doseq [n [100 608 1000 10000 100000]]
      (let [f (:value+grad ((:bind bound) (resize s n)))
            [v g] (f q)]
        (println "ROW" (json/write-str {:name m :variant variant :n n :score v :grad (vec g) :measure (measure f q n)}))
        (flush)))))
;; Diagnostic only. Interpret Raster's scalar pullback IR for these closed,
;; finite double fixtures. No general dispatch, missing cotangents or effects.

(defn scalar-step [expr params cols]
  (let [out (volatile! [])
        [_ bindings grads]
        (with-bindings {#'rev/*gensym-counter* (atom 0)}
          (#'rev/gen-inline-step-gradients ['term expr] '[term] params 1.0))]
    (letfn [(atomize [e]
              (let [v (gensym "v")] (vswap! out conj v e) v))
            (lower [env e]
              (cond
                (number? e) e
                (symbol? e) (or (env e) (throw (ex-info "Unknown input" {:symbol e})))
                (vector? e) (mapv #(lower env %) e)
                :else
                (let [[op x y z] e
                      emit #(lower env %)]
                  (case op
                    let* (lower (reduce (fn [env [k v]] (assoc env k (lower env v)))
                                        env (partition 2 x)) y)
                    clojure.core/nth (nth (emit x) y)
                    if (do (assert (= 'clojure.core/nil? (first x)))
                           (assert (some? (emit (second x)))) (emit z))
                    raster.sci.special/log1pexp
                    (let [a (emit x)]
                      (atomize `(cond (< ~a -37.0) (Math/exp ~a)
                                      (< ~a 18.0) (Math/log1p (Math/exp ~a))
                                      (< ~a 33.6) (+ ~a (Math/exp (- ~a)))
                                      :else ~a)))
                    .invk (do (assert (= 'raster.numeric/_div__m_double_double-impl x))
                              (atomize (list '/ (emit y) (emit z))))
                    (atomize (cons (case op
                                     raster.math/log 'Math/log
                                     raster.math/exp 'Math/exp
                                     (raster.numeric/+ raster.ad.reverse/grad-acc) '+
                                     raster.numeric/- '-
                                     raster.numeric/* '*
                                     raster.numeric// '/)
                                   (mapv emit (rest e))))))))]
      (let [in (concat params cols)
            outputs (lower (zipmap in in) (list 'let* bindings (into ['term] grads)))]
        [@out outputs]))))
;; Split straight-line code by dependence on a varying data column.

(defn schedule [bindings varying]
  (reduce (fn [[outer inner deps] [sym form]]
            (if (some deps (tree-seq coll? seq form))
              [outer (conj inner sym form) (conj deps sym)]
              [(conj outer sym form) inner deps]))
          [[] [] (set varying)] (partition 2 bindings)))

(defn uniform? [xs]
  (and (seq xs) (apply = (map #(Double/doubleToLongBits %) xs))))

(defn fused [{:keys [body addresses columns]}]
  (let [syms (fn [p xs] (mapv #(symbol (str p %)) (range (count xs))))
        params (syms "p" addresses) cols (syms "c" columns)
        arrays (mapv #(with-meta % {:tag 'doubles}) (syms "a" columns))
        gs (syms "g" params)
        e (#'adapter/emit-expr params cols nil (second body))
        [bindings [term & ds]] (scalar-step e params cols)
        paired (map vector cols arrays columns)
        constant (filter #(uniform? (last %)) paired)
        varying (remove #(uniform? (last %)) paired)
        [outer inner] (schedule bindings (map first varying))]
    (eval
     `(fn [~'theta ~'init ~'region]
        (let [~@(mapcat (fn [p j] [p `(aget ~(with-meta 'theta {:tag 'doubles}) ~j)]) params (range))
              ~@(mapcat (fn [a j] [a `(nth (:columns ~'region) ~j)]) arrays (range))
              ~@(mapcat (fn [[c a]] [c `(aget ~a 0)]) constant)
              ~@outer
              n# (long (:size ~'region))]
          (loop [~'i 0 ~'s (double ~'init) ~@(interleave gs (repeat 0.0))]
            (if (< ~'i n#)
              (let [~@(mapcat (fn [[c a]] [c `(aget ~a ~'i)]) varying) ~@inner]
                (recur (inc ~'i) (+ ~'s ~term) ~@(map (fn [g d] `(+ ~g ~d)) gs ds)))
              [~'s (double-array [~@gs])])))))))

(defn probe [s]
  (let [prior (adapter/prepare-series (pop s))
        step (fused (peek s))]
    {:bind (fn [rs]
             (assert (= (mapv uniform? (:columns (peek s))) (mapv uniform? (:columns (peek rs)))))
             (let [prefix (:value+grad ((:bind prior) (pop rs)))]
               {:value+grad
                (fn [q]
                  (let [[v ^doubles g] (prefix q)
                        [score ^doubles h] (step q v (peek rs))]
                    (dotimes [i (alength g)] (aset g i (+ (aget g i) (aget h i))))
                    [score g]))}))}))
(def compiled (into {} (for [m ["linear" "decay" "golf"] [label build] [["baseline" adapter/prepare-series] ["probe" probe]]]
                         [[m label] (build (segments m))])))

(defn sweep []
  (doseq [m ["linear" "decay" "golf"] label ["baseline" "probe"]]
    (run m label (constantly (compiled [m label])))))
(println :warming)
(sweep)
(println :measured)
(sweep)
(shutdown-agents)
