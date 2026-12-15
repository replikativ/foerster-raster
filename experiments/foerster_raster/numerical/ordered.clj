(ns foerster-raster.numerical.ordered
  "Raster CPU adapter for verified Foerster numerical regions. Only the
  operation vocabulary and buffer indices enter code generation."
  (:require [foerster-raster.numerical.kernel :as kernel]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.force :as force]
            [org.replikativ.foerster.ordered.regions :as regions]
            [raster.sci.special]))

(defn- kernel-form [body width carry?]
  (let [cols (mapv #(symbol (str "c" %)) (range width))
        ;; Coordinate reads are loop-invariant. Give reverse AD scalar
        ;; carries so it scatters to the array once per coordinate.
        indices (distinct (keep (fn [[op i]] (when (= op :theta) i))
                                (tree-seq vector? #(filter vector? (rest %)) body)))
        params (into {} (map (fn [i] [i (symbol (str "t" i))])) indices)
        bindings (vec (mapcat (fn [i] [(params i) (list 'raster.arrays/aget 'theta i)]) indices))
        signature (into (cond-> '[theta :- (Array double) cnt :- Long] carry? (into '[initial :- Double]))
                        (mapcat #(vector % :- '(Array double)) cols))]
    (letfn [(emit [[op x y]]
              (case op
                :literal x
                :theta (params x)
                :column (list 'raster.arrays/aget (cols x) 'i)
                :log (list 'Math/log (emit x))
                :softplus (list 'raster.sci.special/log1pexp (emit x))
                :square (list 'let ['z (emit x)] '(raster.numeric/* z z))
                (:add :subtract :multiply :divide)
                (list (case op :add 'raster.numeric/+ :subtract 'raster.numeric/-
                            :multiply 'raster.numeric/* :divide 'raster.numeric//)
                      (emit x) (emit y))))]
      (list 'raster.core/deftm 'kernel signature :- 'Double
            (list 'let bindings (list 'loop (if carry? '[i 0 s initial] '[i 0 s 0.0])
                                      (list 'if '(< i (int cnt))
                                            (list 'let ['term (emit (second body))]
                                                  '(recur (inc i) (raster.numeric/+ s term)))
                                            's)))))))

(defn- layout [region]
  (let [{:keys [columns addresses body]} (numeric/verify! region)]
    ;; JVM functions accept 20 positional arguments, including theta and count.
    (when (> (count columns) 18)
      (throw (ex-info "Region exceeds CPU kernel arity" {:reason :kernel-arity})))
    [(count addresses) (count columns) body]))

(defn prepare
  "Compile a layout once. Bind independently owned data to the same code
  without retaining the original dataset. Active coordinates follow the
  returned addresses on each binding. Values are in natural coordinates."
  [region]
  (let [[dimension width body :as key] (layout region)
        f (kernel/build-kernel (kernel-form body width false))
        bind (fn [{:keys [size columns addresses] :as next-region}]
               (when-not (= key (layout next-region))
                 (throw (ex-info "New numerical layout" {:reason :new-layout})))
               {:addresses addresses
                :value+grad
                (fn [^doubles theta]
                  (when-not (= dimension (alength theta))
                    (throw (ex-info "Wrong parameter count" {:reason :dimension})))
                  (let [[score grad] (apply f theta size columns)]
                    (when-not (and (Double/isFinite (double score))
                                   (= dimension (count grad))
                                   (every? #(Double/isFinite (double %)) grad))
                      (throw (ex-info "Invalid numerical evaluation" {:reason :numerical-range})))
                    [score grad]))})]
    (assoc (bind region) :bind bind)))

(defn block-dist
  "One explicitly initialized HMC site. The binding is a fixed snapshot
  for this target. All factors in the region are already included."
  [{:keys [addresses value+grad]}]
  (block/block-dist
   (block/block {:block/id ::ordered
                 :block/latents (mapv #(hash-map :name % :shape [] :support :real) addresses)}
                {:log-density (fn [theta _] (first (value+grad theta)))
                 :value+grad (fn [theta _] (value+grad theta))})
   nil))

(defn- compile-series [build regions]
  (let [keys (distinct (map layout regions))
        _ (when (or (empty? keys) (> (count keys) 32) (some #(> (second %) 17) keys))
            (throw (ex-info "Unsupported reduction series" {:reason :kernel-budget})))
        kernels (into {} (map (fn [[_ width body :as key]]
                                [key (build (kernel-form body width true))])) keys)
        bind (fn [segments]
               (let [addresses (:addresses (first segments))
                     dim (count addresses)
                     steps (mapv (fn [{:keys [size columns] :as region}]
                                   (let [f (get kernels (layout region))]
                                     (when-not (and f (= addresses (:addresses region)))
                                       (throw (ex-info "New numerical layout" {:reason :new-layout})))
                                     (fn [theta s] (apply f theta size s columns)))) segments)]
                 (when (empty? steps) (throw (ex-info "Empty score" {:reason :empty})))
                 {:addresses addresses
                  :value+grad
                  (fn [^doubles theta]
                    (when-not (= dim (alength theta))
                      (throw (ex-info "Wrong parameter count" {:reason :dimension})))
                    (let [grad (double-array dim)
                          score (reduce (fn [s step]
                                          (let [[v g] (step theta s)]
                                            (when-not (= dim (count g))
                                              (throw (ex-info "Invalid gradient" {:reason :dimension})))
                                            (dotimes [j dim]
                                              (aset grad j (+ (aget grad j) (double (nth g j)))))
                                            v)) 0.0 steps)]
                      (when-not (and (Double/isFinite (double score))
                                     (every? #(Double/isFinite (double %)) grad))
                        (throw (ex-info "Invalid numerical evaluation" {:reason :numerical-range})))
                      [score grad]))}))]
    (assoc (bind regions) :bind bind :kernel-count (count kernels))))

(defn prepare-series
  "Compile distinct reduction shapes once. Each reduction starts at the
  preceding score. Their pullbacks add because the carry is additive."
  [regions]
  (compile-series kernel/build-kernel regions))

(defn inspect
  "Compile local score probes for a concrete mixed model application.
  No call to the application, no trace transformation. Probe gradients
  omit factors outside their region and are not full conditional targets."
  ([application] (inspect application {}))
  ([application snapshots]
   ;; The cache holds only generated code. Every region binds its own
   ;; columns and addresses. There is no cross-model or process cache.
   (let [build (memoize kernel/build-kernel)]
     (mapv (fn [{:keys [kind segments] :as entry}]
             (if (= :numerical kind)
               (try
                 (let [{:keys [value+grad addresses]} (compile-series build segments)]
                   {:kind :probe :addresses addresses :value+grad value+grad})
                 (catch clojure.lang.ExceptionInfo e
                   {:kind :ordinary :reason (or (:reason (ex-data e)) :backend)}))
               (dissoc entry :score)))
           (regions/bind application snapshots)))))

(defn partial-hmc
  "Use a discovered local score for scalar HMC. Inference must run the
  same application. The original trace retains all observations."
  [application address iterations options]
  (force/kernel iterations address (force/prepare application address prepare-series) options))

(defn prepare-snapshot
  "Specialize a short series of single-row regions into one ordered sum.
  Own a frozen snapshot of column values. Never rebind this code to new data."
  [segments]
  (let [addresses (:addresses (first segments))
        budget (volatile! 512)
        term (fn [segment]
               (let [{:keys [body columns size]} (numeric/verify! segment)]
                 (when-not (and (= size 1) (= addresses (:addresses segment)))
                   (throw (ex-info "Expected compatible singleton regions" {:reason :snapshot-layout})))
                 (letfn [(freeze [[op x :as node]]
                           (when (neg? (vswap! budget dec))
                             (throw (ex-info "Snapshot expression budget" {:reason :snapshot-budget})))
                           (case op
                             :column [:literal (aget ^doubles (columns x) 0)]
                             (:theta :literal) node
                             (into [op] (map freeze (rest node)))))]
                   (freeze (second body)))))
        _ (when-not (<= 1 (count segments) 16)
            (throw (ex-info "Snapshot segment budget" {:reason :snapshot-budget})))
        sum (reduce (fn [s x] [:add s (term x)]) [:literal 0.0] segments)]
    (dissoc (prepare {:addresses addresses :size 1 :columns [] :body [:ordered-sum sum]}) :bind)))
