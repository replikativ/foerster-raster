(ns foerster-raster.numerical.cpu
  "Experimental Raster CPU consumer. Only the closed numerical vocabulary
  reaches the compiler. Foerster supplies the reference score and validates exceptional inputs."
  (:require [org.replikativ.foerster.inference.numerical :as numerical]
            [raster.ad.reverse :as rev]
            [raster.arrays]
            [raster.core]
            [raster.numeric]
            [raster.sci.special]))

(defn- layout [{:keys [expression columns sites conditional?]}]
  (let [params (volatile! [])
        bindings (volatile! [])
        field (fn [type value]
                (let [id (symbol (str "p" (count @params)))]
                  (vswap! params conj [id type value])
                  id))]
    (letfn [(emit [[op x y]]
              (case op
                (:theta :input) (let [indices (columns x)
                                      index (if (= indices (range (count sites)))
                                              'i
                                              (list 'raster.arrays/aget (field '(Array long) (long-array indices)) 'i))]
                                  (list 'raster.arrays/aget (if (= :theta op) 'theta 'forecast) index))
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
            signature (into (cond-> '[theta :- (Array double) initial :- Double]
                              conditional? (into '[forecast :- (Array double)])
                              true (into '[cnt :- Long]))
                            (mapcat (fn [[sym type]] [sym :- type]) params))]
        {:form (list 'raster.core/deftm 'kernel signature :- 'Double
                     (list 'loop '[i 0 s initial]
                           (list 'if '(< i (int cnt))
                                 (list 'let (into @bindings ['term term])
                                       '(recur (inc i) (raster.numeric/+ s term)))
                                 's)))
         :conditional? conditional?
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

(defn backend
  "Compile only closed batches. Rebinding never captures the first dataset."
  [batches]
  (let [layouts (mapv layout batches)
        kernels (into {} (map (fn [form] [form (build-kernel form)]))
                      (distinct (map :form layouts)))
        bind-layouts (fn [layouts]
                       (when (every? #(contains? kernels (:form %)) layouts)
                         (mapv (fn [{:keys [form args conditional?]}]
                                 (let [kernel (kernels form)]
                                   (if conditional?
                                     (fn [theta initial forecast] (apply kernel theta initial forecast args))
                                     (fn [theta initial] (apply kernel theta initial args)))))
                               layouts)))]
    {:runs (bind-layouts layouts)
     :kernel-count (count kernels)
     :bind (fn [new-batches] (bind-layouts (mapv layout new-batches)))}))

(defn prepare [application]
  (numerical/prepare application backend))

(defn reusable-backend
  "Caller-owned reuse of one family of kernels. Replace on a layout miss.
  Only the binding function survives between calls, never the bound runs."
  ([] (reusable-backend backend))
  ([compile-batches]
   (let [binder (atom nil)]
     (fn [batches]
       (locking binder
         (if-let [runs (when-let [bind @binder] (bind batches))]
           {:runs runs}
           (let [compiled (compile-batches batches)]
             (reset! binder (:bind compiled))
             compiled)))))))
