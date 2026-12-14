(ns foerster-raster.numerical.plan
  "Experimental, data-only lowering of closed Foerster applications.
  A factor contributes to every latent coordinate it reads, including
  its own value at a sample site. All incident factors must be covered
  before we offer a derivative for that coordinate."
  (:require [foerster-raster.numerical.laws :as laws]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.inference.compiled :as c]))

(defrecord ^:private Latent [site])

(defn- decline [reason data]
  (throw (ex-info "No numerical lowering" (assoc data :type ::unsupported :reason reason))))

;; Only resolved, strict operations with a known scalar signature. New
;; operations require an explicit lowering and a corresponding backend rule.
(def ^:private signatures
  {['clojure.core/+ 2] :add ['clojure.core/- 2] :sub
   ['clojure.core/* 2] :mul ['clojure.core/- 1] :neg ['Math/exp 1] :exp})

(defn- scalar [index x]
  (cond
    (instance? Latent x)
    (if-some [i (get index (:site x))]
      [:theta i]
      (decline :unresolved-read {:site (:site x)}))

    (or (double? x) (and (int? x) (<= -9007199254740992 x 9007199254740992)))
    (if (Double/isFinite (double x))
      [:data (double x)]
      (decline :nonfinite-input {}))

    (seq? x)
    (let [signature [(first x) (dec (count x))]]
      (if-let [op (signatures signature)]
        (into [op] (map #(scalar index %) (rest x)))
        (decline :operation {:signature signature})))

    :else (decline :non-scalar {})))

(defn- constructor [expr]
  ;; Only the analyzer's resolved distribution constructors can supply a
  ;; nested law. Never execute an input function or resolve a bare name.
  (let [op (when (seq? expr) (first expr))]
    (when-not (and (qualified-symbol? op) (= "org.replikativ.foerster.dist" (namespace op)))
      (decline :law {}))
    [(symbol (name op)) (rest expr)]))

(defn- lower-law [index [ctor args]]
  (let [{:keys [params] :as capability} (laws/capabilities ctor)]
    (when-not capability (decline :law {:ctor ctor}))
    (when-not (= (count params) (count args)) (decline :arity {:ctor ctor}))
    (assoc capability :args
           (mapv (fn [param arg]
                   (case param
                     :law (lower-law index (constructor arg))
                     :scalar (scalar index arg)))
                 params args))))

(defn- factor [index [id {:keys [address kind observed dist reads]}]]
  (let [dependencies (cond-> reads (= kind :latent) (conj id))
        base {:site id :address address :dependencies dependencies}]
    (try
      (if (= :factor kind)
        (assoc base :score (scalar index (:expr (first (:args dist)))))
        (let [args (mapv :expr (:args dist))
              [ctor :as node] (if-let [ctor (:ctor dist)]
                                [ctor args]
                                (constructor (first args)))
              law (lower-law index node)
              rule (get law kind)]
          (when-not (and rule (or (not= kind :latent) (:support law)))
            (decline :law {:ctor ctor}))
          (assoc base
                 :support (:support law)
                 :score-law (when (and (:standard? law) (:exact-score? law)
                                       ((:exact-score? law) (:args law))) ctor)
                 :score (or (rule (scalar index (if (= kind :latent) (->Latent id) (:value observed)))
                                  (:args law))
                            (decline :domain {:ctor ctor})))))
      (catch clojure.lang.ExceptionInfo e
        (if (= ::unsupported (:type (ex-data e)))
          (assoc base :refusal (dissoc (ex-data e) :type))
          (throw e))))))

(defn- template [score]
  (let [values (volatile! [])]
    (letfn [(visit [[op x :as expr]]
              (case op
                (:theta :data) (let [slot (count @values)]
                                 (vswap! values conj x)
                                 [op slot])
                (into [op] (map visit (rest expr)))))]
      [(visit score) @values])))

(defn- batch [rows]
  {:expression (:expression (first rows))
   :sites (mapv :site rows)
   :columns (apply mapv vector (map :values rows))})

(defn- plan-graph [graph]
  (let [sites (sort-by key (:sites graph))
        latent-ids (mapv key (filter #(= :latent (:kind (val %))) sites))
        index (zipmap latent-ids (range))
        factors (mapv (partial factor index) sites)
        refused (filterv :refusal factors)
        blocked (into #{} (mapcat :dependencies) refused)
        eligible (filterv #(not (blocked %)) latent-ids)
        supports (into {} (map (juxt :site :support)) factors)
        eligible-set (set eligible)
        rows (for [{:keys [site score dependencies]} factors
                   :when (some eligible-set dependencies)
                   :let [[expression values] (template score)]]
               {:site site :expression expression :values values})
        groups (group-by :expression rows)
        batches (mapv (comp batch groups) (distinct (map :expression rows)))]
    {:status (cond (empty? eligible) :declined
                   (= eligible latent-ids) :complete
                   :else :partial)
     :addresses (mapv #(get-in graph [:sites % :address]) latent-ids)
     :coordinates (mapv index eligible)
     :supports (mapv supports eligible)
     :refusals refused
     ;; Even a constant or frozen site omitted from the gradient matters
     ;; for a joint. Never silently switch to a regrouped sum.
     :score-laws (set (keep :score-law factors))
     :score-mode (if (and (seq eligible) (every? :score-law factors)
                          (= (map key sites) (mapcat :sites batches)))
                   :fused :reference)
     :batches batches}))

(defn inspect
  "Inspect without running the model or compiling Raster. A partial plan
  is a conditional derivative with all other coordinates held fixed."
  [application]
  (if-let [[model args] (a/application-parts application)]
    (try
      (let [graph (a/automatic-instance model args ->Latent)]
        (if-let [why (seq (c/refusals graph))]
          {:status :declined :refusals (vec why)}
          (plan-graph graph)))
      (catch clojure.lang.ExceptionInfo e
        (if (= ::a/trace-required (:type (ex-data e)))
          {:status :declined :refusals [(select-keys (ex-data e) [:reason])]}
          (throw e))))
    {:status :declined :refusals [{:reason :opaque-factory}]}))
