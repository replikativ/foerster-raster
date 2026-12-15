(ns foerster-raster.numerical.trajectory-bench
  "Bounded straight-line compilation probe. No inference dispatch."
  (:require [foerster-raster.numerical.ordered :as r]
            [foerster-raster.numerical.geometry-bench :as geo]
            [foerster-raster.numerical.cost-bench :as cost]
            [foerster-raster.numerical.kernel :as kernel]
            [org.replikativ.foerster.ordered.dense :as dense]
            [org.replikativ.foerster.analysis :as a]
            [raster.compiler.pipeline :as pipeline]))

(defn- trajectory-form [dim n]
  (let [ids (range dim)
        vars (fn [s j] (mapv #(symbol (str s j "_" %)) ids))
        pair #(vec (interleave %1 %2))
        init (fn [s] (map #(list 'raster.arrays/aget s %) ids))
        add (fn [x k y] (list 'raster.numeric/+ x (list 'raster.numeric/* k y)))
        initial (into '[half (raster.numeric/* 0.5 h)] (concat (pair (vars "q" 0) (init 'theta))
                                                               (pair (vars "p" 0) (init 'momentum))))
        vg #(symbol (str "vg" %))
        stage (fn [i]
                (let [q (vars "q" i) p (vars "p" i) v (vars "p" (inc i))
                      grads (map #(list 'double (list 'nth (vg i) (inc %))) ids)
                      factor (if (or (= i 0) (= i n)) 'half 'h)]
                  (concat [(vg i) (apply list '(raster.ad.reverse/value+grad (var kernel)) q)]
                          (pair v (map #(add %1 factor %2) p grads))
                          (when (< i n) (pair (vars "q" (inc i)) (map #(add %1 'h %2) q v))))))]
    (list 'raster.core/deftm 'trajectory '[theta :- (Array double) momentum :- (Array double) h :- Double] :- 'Object
          (list 'let (into initial (mapcat stage) (range (inc n)))
                (into [(list 'double (list 'nth (vg n) 0))] (concat (vars "q" n) (vars "p" (inc n))))))))

(defn- build [segments n]
  (let [{:keys [addresses form]} (r/scalar-score-form segments)]
    (when-not (and (pos-int? n) (<= n 8) (<= (* n (count addresses)) 40))
      (throw (ex-info "Trajectory expansion budget" {:reason :trajectory-size})))
    (kernel/with-kernel form
      (fn [_]
        (eval (trajectory-form (count addresses) n))
        (pipeline/compile-aot (ns-resolve *ns* 'trajectory))))))

(defn run [id model n]
  (let [segments (geo/segments (a/application model))
        d (count (:addresses (first segments)))
        vg (:value+grad (r/prepare-scalars segments))
        reference (fn [q p h]
                    (let [x (aclone ^doubles q) v (aclone ^doubles p)
                          [_ g] (vg x)
                          [s] (#'dense/integrate! vg x v g h n)]
                      (into (into [s] x) v)))
        t (System/nanoTime)
        f (build segments n)
        setup (/ (- (System/nanoTime) t) 1e9)
        x (double-array (repeat d 0.125))
        rng (java.util.Random. 45)
        draw #(double-array (repeatedly d (fn [] (.nextGaussian rng))))]
    ;; Removing the compiler namespace must leave a self-contained kernel.
    ;; Exercise both momentum directions and all endpoint fields.
    (doseq [h [0.1 -0.1] i (range 32)]
      (let [q (draw) p (draw)
            expected (reference q p h)
            result (f q p h)]
        (when-not (and (= (count expected) (count result))
                       (every? #(< (abs %) 1e-9) (map - expected result)))
          (throw (ex-info "Endpoint mismatch" {:model id :step-size h :trial i})))))
    (let [result {:model id :steps n :setup setup
                  :host (#'cost/measure 1000 #(reference x x 0.1))
                  :compiled (#'cost/measure 1000 #(f x x 0.1))}]
      (println result)
      result)))

(defn -main [& _]
  (try
    (spit "target/cost/trajectory.edn"
          (pr-str [(run :hierarchy geo/hierarchy 2)
                   (run :hierarchy geo/hierarchy 8)
                   (run :shell geo/shell 2)]))
    (finally (shutdown-agents))))
