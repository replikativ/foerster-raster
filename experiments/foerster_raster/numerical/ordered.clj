(ns foerster-raster.numerical.ordered
  "Raster CPU adapter for verified Foerster numerical regions. Only the
  operation vocabulary and buffer indices enter code generation."
  (:require [clojure.walk :as walk]
            [foerster-raster.numerical.kernel :as kernel]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.force :as force]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.regions :as regions]
            [raster.par]
            [raster.sci.special]))

(defn- emit-expr [params column inputs expr]
  (letfn [(emit [[op x y]]
            (case op
              :literal x
              :theta (params x)
              :column (column x)
              :fold 'terminal
              :carry (symbol (str "state" x))
              :input (list 'raster.arrays/aget (inputs x) 'j)
              :exp (list 'Math/exp (emit x))
              :sin (list 'Math/sin (emit x))
              :cos (list 'Math/cos (emit x))
              :tanh (list 'Math/tanh (emit x))
              :log (list 'Math/log (emit x))
              :softplus (list 'raster.sci.special/log1pexp (emit x))
              :square (list 'let ['z (emit x)] '(raster.numeric/* z z))
              (:add :subtract :multiply :divide)
              (list (case op :add 'raster.numeric/+ :subtract 'raster.numeric/-
                          :multiply 'raster.numeric/* :divide 'raster.numeric//)
                    (emit x) (emit y))))]
    (emit expr)))

(defn- emit-term [params cols expr]
  (emit-expr params #(list 'raster.arrays/aget (cols %) 'i) nil expr))

(defn- parameters [dim]
  (mapv #(symbol (str "t" %)) (range dim)))

(defn- scalar-args [params]
  (vec (mapcat #(vector % :- 'Double) params)))

(defn- coordinate-indices [body]
  (vec (distinct (keep (fn [[op i]] (when (= op :theta) i))
                       (tree-seq vector? #(filter vector? (rest %)) body)))))

(defn- kernel-form [body width carry? indexed?]
  (let [cols (mapv #(symbol (str "c" %)) (range width))
        ;; Coordinate reads are loop-invariant. Give reverse AD scalar
        ;; carries so it scatters to the array once per coordinate.
        indices (coordinate-indices body)
        groups (when indexed? (mapv #(symbol (str "g" %)) indices))
        params (if indexed?
                 (fn [i] (list 'raster.arrays/aget 'theta (list 'raster.arrays/aget (groups i) 'i)))
                 (into {} (map (fn [i] [i (symbol (str "t" i))])) indices))
        bindings (if indexed? [] (vec (mapcat (fn [i] [(params i) (list 'raster.arrays/aget 'theta i)]) indices)))
        signature (into (cond-> '[theta :- (Array double) cnt :- Long] carry? (into '[initial :- Double]))
                        (concat (mapcat #(vector % :- '(Array double)) cols)
                                (mapcat #(vector % :- '(Array long)) groups)))]
    (list 'raster.core/deftm 'kernel signature :- 'Double
          (if indexed?
            (list 'raster.par/reduce 's 'initial 'i 'cnt
                  (list 'raster.numeric/+ 's (emit-term params cols (second body))))
            (list 'let bindings (list 'loop (if carry? '[i 0 s initial] '[i 0 s 0.0])
                                      (list 'if '(< i (int cnt))
                                            (list 'let ['term (emit-term params cols (second body))]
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
        f (kernel/build-kernel (kernel-form body width false false))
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

(defn- scalar-reduction [build dim width body active]
  ;; Only differentiate coordinates used by this segment. An inactive
  ;; coordinate contributes zero, independently of Raster's nil ABI.
  (let [params (parameters dim)
        cols (mapv #(symbol (str "c" %)) (range width))
        signature (into (into (scalar-args params) '[cnt :- Long initial :- Double])
                        (mapcat #(vector % :- '(Array double)) cols))
        expr (emit-term params cols (second body))
        form (list 'raster.core/deftm 'kernel signature :- 'Double
                   (list 'raster.par/reduce 's 'initial 'i 'cnt (list 'raster.numeric/+ 's expr)))
        f (build form active)]
    (fn [theta size s columns]
      (let [result (apply f (concat theta [size s] columns))
            g (double-array dim)]
        (doseq [i active] (aset g i (double (nth result (inc i)))))
        [(first result) g]))))

(defn- series-layout [{:keys [body addresses size columns folds] :as region}]
  (if-not (contains? region :folds)
    (layout region)
    (do
      (numeric/verify-folds! region)
      (let [nodes (filter #(= :fold (first %))
                          (tree-seq vector? #(filter vector? (rest %)) body))
            [_ id :as fold] (first nodes)
            width (count (:columns (get folds id)))]
        (when-not (and (= 1 size) (= 1 (count nodes)) (= #{id} (set (keys folds))))
          (throw (ex-info "Expected one fold in a singleton score" {:reason :fold-layout})))
        (when (> (+ (count addresses) (count columns) width 2) 20)
          (throw (ex-info "Fold exceeds CPU kernel arity" {:reason :kernel-arity})))
        [(count addresses) (count columns) body fold width]))))

(defn- compile-fold [build [dim width body [_ id init step out] input-width]]
  ;; The incoming score is added at the terminal or threaded through a
  ;; verified additive scan. Neither path lets it drive the dynamics.
  (let [params (parameters dim)
        cols (mapv #(symbol (str "c" %)) (range width))
        inputs (mapv #(symbol (str "x" %)) (range input-width))
        emit (partial emit-expr params cols inputs)
        signature (into (into (scalar-args (concat params cols)) '[cnt :- Long initial :- Double])
                        (mapcat #(vector % :- '(Array double)) inputs))
        scan? (= :ordered-scan (first body))
        slots (mapv #(symbol (str "state" %)) (range (dec (count init))))
        starts (cond-> (mapv emit (rest init)) scan? (assoc out 'initial))
        recurrence (list 'loop (into '[j 0] (interleave slots starts))
                         (list 'if '(< j (int cnt))
                               (list* 'recur '(inc j) (map emit (rest step))) (slots out)))
        form (list 'raster.core/deftm 'kernel signature :- 'Double
                   (if scan? recurrence
                       (list 'let ['terminal recurrence] (list 'raster.numeric/+ 'initial (emit (second body))))))
        active (vec (sort (coordinate-indices body)))
        _ (when (empty? active)
            (throw (ex-info "A fold needs an active coordinate" {:reason :constant-fold})))
        f (build form active)]
    (fn [theta s region]
      (let [{:keys [size columns]} (get (:folds region) id)
            values (map #(aget ^doubles % 0) (:columns region))
            result (apply f (concat theta values [size s] columns))
            g (double-array dim)]
        (doseq [i active] (aset g i (double (nth result (inc i)))))
        [(first result) g]))))

(defn- reduction-layout [region]
  ;; Validate before erasing coordinate identities. The generated gather
  ;; columns are private snapshots, never accepted from an external region.
  (let [[dim width body fold :as key] (series-layout region)]
    (if fold
      {:region region :key key}
      (let [slots (volatile! [])
            template (walk/postwalk
                      (fn [node]
                        (if (and (vector? node) (= :theta (first node)))
                          [:theta (dec (count (vswap! slots conj (second node))))]
                          node)) body)]
        (cond-> {:region region :key key}
          (and (seq @slots) (<= (+ width (count @slots)) 17))
          (assoc :template [dim width template nil nil :indexed] :slots @slots))))))

(defn- indexed-templates [layouts]
  (into #{} (keep (fn [[template xs]]
                    (when (and template (next (distinct (map :key xs)))) template)))
        (group-by :template layouts)))

(defn- pack-run [run]
  (let [{:keys [template slots]} (first run)
        width (second template)
        n (reduce + (map #(get-in % [:region :size]) run))]
    (when (> n Integer/MAX_VALUE)
      (throw (ex-info "Index buffer exceeds JVM array size" {:reason :kernel-budget})))
    ;; Only the coordinates read by this run need a local gradient.
    ;; Preserve aliasing by assigning one local slot per distinct coordinate.
    (let [coords (vec (distinct (mapcat :slots run)))
          local (zipmap coords (range))
          data (vec (repeatedly width #(double-array n)))
          groups (vec (repeatedly (count slots) #(long-array n)))]
      (reduce (fn [offset {:keys [slots] {:keys [size columns]} :region}]
                (dotimes [i width]
                  (System/arraycopy (columns i) 0 (data i) offset size))
                (dotimes [i (count slots)]
                  (java.util.Arrays/fill ^longs (groups i) (int offset) (int (+ offset size)) (long (local (slots i)))))
                (+ offset size)) 0 run)
      {:columns (into data groups) :size n :scatter (int-array coords)})))

(defn- execution-key [indexed {:keys [template key]}]
  (if (contains? indexed template) template key))

(defn- compile-step [build scalars? fold-builder [dim width body fold _ indexed? :as key]]
  (if fold
    (fold-builder build key)
    (let [active (when (and scalars? (not indexed?) (<= (+ dim width 2) 20))
                   (vec (sort (coordinate-indices body))))
          f (if (seq active)
              (scalar-reduction build dim width body active)
              (let [kernel (build (kernel-form body width true indexed?))]
                (fn [theta size s columns] (apply kernel theta size s columns))))]
      (fn [theta s region] (f theta (:size region) s (:columns region))))))

(defn- bind-step [f region ^ints scatter]
  (fn [^doubles theta s ^doubles grad]
    (let [n (if scatter (alength scatter) (alength theta))
          x (if scatter
              (let [local (double-array n)]
                (dotimes [i n] (aset local i (aget theta (aget scatter i))))
                local)
              theta)
          [v g] (f x s region)]
      (when-not (= n (count g))
        (throw (ex-info "Invalid gradient" {:reason :dimension})))
      (dotimes [i n]
        (let [j (if scatter (aget scatter i) i)]
          (aset grad j (+ (aget grad j) (double (nth g i))))))
      v)))

(defn- bind-series [layouts kernels indexed]
  (let [addresses (get-in (first layouts) [:region :addresses])
        dim (count addresses)
        key-of (partial execution-key indexed)
        bind-run (fn [run]
                   (let [key (key-of (first run))
                         f (get kernels key)]
                     (when-not (and f (every? #(= addresses (get-in % [:region :addresses])) run))
                       (throw (ex-info "New numerical layout" {:reason :new-layout})))
                     (if (indexed key)
                       (let [packed (pack-run run)] [(bind-step f packed (:scatter packed))])
                       (map #(bind-step f (:region %) nil) run))))
        steps (into [] (mapcat bind-run) (partition-by key-of layouts))]
    (when (empty? steps) (throw (ex-info "Empty score" {:reason :empty})))
    {:addresses addresses
     :value+grad
     (fn [^doubles theta]
       (when-not (= dim (alength theta))
         (throw (ex-info "Wrong parameter count" {:reason :dimension})))
       (let [grad (double-array dim)
             score (reduce (fn [s step] (step theta s grad)) 0.0 steps)]
         (when-not (and (Double/isFinite (double score))
                        (every? #(Double/isFinite (double %)) grad))
           (throw (ex-info "Invalid numerical evaluation" {:reason :numerical-range})))
         [score grad]))}))

(defn- compile-series [build regions scalars? fold-builder]
  (let [layouts (mapv reduction-layout regions)
        indexed (indexed-templates layouts)
        keys (distinct (map (partial execution-key indexed) layouts))]
    (when (or (empty? keys) (> (count keys) 32) (some #(> (second %) 17) keys))
      (throw (ex-info "Unsupported reduction series" {:reason :kernel-budget})))
    (let [kernels (into {} (map (fn [k] [k (compile-step build scalars? fold-builder k)])) keys)]
      (assoc (bind-series layouts kernels indexed)
             :bind #(bind-series (mapv reduction-layout %) kernels indexed)
             :kernel-count (count kernels) :indexed-kernel-count (count indexed)))))

(defn prepare-series
  "Compile distinct reduction shapes once. Each reduction starts at the
  preceding score. Their pullbacks add because the carry is additive."
  [regions]
  (compile-series kernel/build-kernel regions false compile-fold))

(defn prepare-scalar-series
  "Opt into additive reductions with scalar adjoints where arity permits.
  Parallel schedules may reassociate the sum. Preserve
  the array backend for wider layouts and keep data columns rebindable."
  [regions]
  (compile-series kernel/build-kernel regions true compile-fold))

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
                 (let [{:keys [value+grad addresses]} (compile-series build segments false compile-fold)]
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

(defn simulation-hmc
  "Use a recurrence as a single-coordinate local force. Acceptance still replays the task."
  [application address iterations options]
  (force/kernel iterations address
                (force/prepare application address residual/specialize-folds prepare-series)
                options))

(defn- snapshot-region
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
    (numeric/verify! {:addresses addresses :size 1 :columns [] :body [:ordered-sum sum]})))

(defn prepare-snapshot
  "Specialize a short series of single-row regions into one ordered sum.
  Own a frozen snapshot of column values. Never rebind this code to new data."
  [segments]
  (dissoc (prepare (snapshot-region segments)) :bind))

(defn scalar-score-form
  "Verified fixed-layout score shared by the gradient and trajectory experiments."
  [segments]
  (let [{:keys [addresses body]} (snapshot-region segments)
        dim (count addresses)
        _ (when (> dim 16)
            (throw (ex-info "Too many scalar inputs" {:reason :scalar-arity})))
        params (parameters dim)
        signature (scalar-args params)
        form (list 'raster.core/deftm 'kernel signature :- 'Double
                   (emit-term params [] (second body)))]
    {:addresses addresses :form form}))

(defn prepare-scalars
  "Compile a frozen score with scalar inputs and scalar adjoints. Keep the
  same external double array interface as the reduction backend."
  [segments]
  (let [{:keys [addresses form]} (scalar-score-form segments)
        dim (count addresses)
        f (kernel/build-kernel form (vec (range dim)))]
    {:addresses addresses
     :value+grad (fn [^doubles theta]
                   (when-not (= dim (alength theta))
                     (throw (ex-info "Wrong parameter count" {:reason :dimension})))
                   (let [v (vec (apply f theta))]
                     (when-not (and (= (inc dim) (count v))
                                    (every? #(Double/isFinite (double %)) v))
                       (throw (ex-info "Invalid numerical evaluation" {:reason :numerical-range})))
                     [(first v) (subvec v 1)]))}))
