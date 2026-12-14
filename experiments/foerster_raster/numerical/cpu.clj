(ns foerster-raster.numerical.cpu
  "Experimental Raster CPU consumer. Only the closed numerical vocabulary
  reaches the compiler. Foerster supplies the reference score and validates exceptional inputs."
  (:require [foerster-raster.numerical.plan :as plan]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.inference.compiled :as c]
            [foerster-raster.numerical.laws :as laws]
            [org.replikativ.foerster.runtime.choice :as choice]
            [raster.ad.reverse :as rev]
            [raster.arrays]
            [raster.core]
            [raster.numeric]
            [raster.sci.special]))

(defn- layout [{:keys [expression columns sites]}]
  (let [params (volatile! [])
        bindings (volatile! [])
        field (fn [type value]
                (let [id (symbol (str "p" (count @params)))]
                  (vswap! params conj [id type value])
                  id))]
    (letfn [(emit [[op x y]]
              (case op
                :theta (let [indices (columns x)
                             index (if (= indices (range (count sites)))
                                     'i
                                     (list 'raster.arrays/aget (field '(Array long) (long-array indices)) 'i))]
                         (list 'raster.arrays/aget 'theta index))
                :data (let [values (columns x)]
                        (if (apply = (map #(Double/doubleToLongBits %) values))
                          (field 'Double (first values))
                          (list 'raster.arrays/aget (field '(Array double) (double-array values)) 'i)))
                :scaled-square (let [scale (emit x)
                                     value (emit y)
                                     z (symbol (str "z" (count @bindings)))]
                                 (vswap! bindings into [z value])
                                 (list 'raster.numeric/* (list 'raster.numeric/* scale z) z))
                :softplus (list 'raster.sci.special/log1pexp (emit x))
                :exp (list 'Math/exp (emit x))
                :log (list 'Math/log (emit x))
                :neg (list 'raster.numeric/- (emit x))
                (:add :sub :mul :div)
                (list (case op :add 'raster.numeric/+ :sub 'raster.numeric/-
                            :mul 'raster.numeric/* :div 'raster.numeric//)
                      (emit x) (emit y))))]
      (let [term (emit expression)
            params @params
            signature (into '[theta :- (Array double) initial :- Double cnt :- Long]
                            (mapcat (fn [[sym type]] [sym :- type]) params))]
        {:form (list 'raster.core/deftm 'kernel signature :- 'Double
                     (list 'loop '[i 0 s initial]
                           (list 'if '(< i (int cnt))
                                 (list 'let (into @bindings ['term term])
                                       '(recur (inc i) (raster.numeric/+ s term)))
                                 's)))
         :args (into [(count sites)] (map last params))}))))

(defn- build-kernel [form]
  ;; Compiled reverse AD currently requires a named deftm. Keep the
  ;; generated Vars out of caller namespaces, even on a compiler error.
  (let [name (gensym "foerster_raster.generated.kernel")]
    (try
      (binding [*ns* (create-ns name)]
        (clojure.core/refer 'clojure.core)
        (eval form)
        (let [f (rev/value+grad (ns-resolve *ns* 'kernel) :wrt [0] :compile? true)]
          (when-not (::rev/compiled? (meta f))
            (throw (ex-info "Raster declined compiled reverse AD"
                            {:reason :uncompiled :failure (::rev/compile-failure (meta f))})))
          f))
      (finally (remove-ns name)))))

(defn- check-vector [^doubles x n]
  (when-not (and (instance? double/1 x) (= n (alength x)))
    (throw (ex-info "Wrong latent vector shape" {:expected n})))
  x)

(defn- description [{:keys [addresses coordinates supports]}]
  ;; Kernels operate on natural values. Foerster owns the transforms,
  ;; log-Jacobian and gradient pullback, including on a partial block.
  (let [base {:block/id :numerical :block/target :complete-conditional}]
    (if (every? #{:real} supports)
      (assoc base :block/latents [{:name :theta :shape [(count coordinates)] :support :real}])
      (assoc base :block/coordinates :constrained
             :block/latents (mapv (fn [i support]
                                    {:name (addresses i) :shape [] :support support})
                                  coordinates supports)))))

(defn- materialize [application {:keys [coordinates addresses status score-mode] :as p} layouts kernels]
  (let [[model args] (a/application-parts application)
        {:keys [log-density] actual :addresses} (apply c/compile-density model args)
        _ (when-not (= addresses actual) (throw (ex-info "Latent order changed" {})))
        n (count addresses)
        k (count coordinates)
        expand (fn [^doubles x fixed]
                 (check-vector x k)
                 (if (= :complete status)
                   x
                   (let [full (aclone ^doubles (check-vector fixed n))]
                     (dotimes [i k] (aset full (int (coordinates i)) (aget x i)))
                     full)))
        guards (mapv #(get-in laws/capabilities [% :standard?]) (:score-laws p))
        runs (mapv (fn [{:keys [form args]}] [(kernels form) args]) layouts)
        vg (fn [x fixed]
             (let [full (expand x fixed)
                   fuse? (and (= :fused score-mode)
                              (choice/standard-scoring?)
                              (every? (fn [standard?] (standard?)) guards))
                   reference (when-not fuse? (log-density full))
                   dx (double-array k)
                   joint (reduce
                          (fn [sum [kernel args]]
                            (let [[value grad] (apply kernel full (if fuse? sum 0.0) args)]
                              (dotimes [i k]
                                (aset dx i (+ (aget dx i) (aget ^doubles grad (int (coordinates i))))))
                              value))
                          0.0 runs)]
               ;; Exceptional inputs retain Foerster's validation and
               ;; distinction between a thrown error and an infinite score.
               [(or reference (if (Double/isFinite joint) joint (log-density full))) dx]))]
    (assoc (dissoc p :batches)
           :active-addresses (mapv addresses coordinates)
           :block (block/block (description p)
                               {:log-density (fn [x fixed] (log-density (expand x fixed)))
                                :value+grad vg}))))

(defn prepare
  "Compile one inspectable application. The returned :bind function can
  reuse the kernels on a fresh application with compatible layouts. It
  captures no input arrays. No global cache or implicit recompilation."
  [application]
  (let [p (plan/inspect application)]
    (if (= :declined (:status p))
      p
      (let [layouts (mapv layout (:batches p))
            kernels (into {} (map (fn [form] [form (build-kernel form)]))
                          (distinct (map :form layouts)))
            bind-plan (fn [app]
                        (let [new-plan (plan/inspect app)
                              new-layouts (mapv layout (:batches new-plan))]
                          (cond
                            (= :declined (:status new-plan)) new-plan
                            (every? #(contains? kernels (:form %)) new-layouts)
                            (materialize app new-plan new-layouts kernels)
                            :else {:status :declined :refusals [{:reason :new-layout}]})))]
        (assoc (materialize application p layouts kernels)
               :bind bind-plan :kernel-count (count kernels))))))
