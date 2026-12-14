(ns foerster-raster.numerical.plan
  "Experimental, data-only lowering of closed Foerster applications.
  A factor contributes to every latent coordinate it reads, including
  its own value at a sample site. All incident factors must be covered
  before we offer a derivative for that coordinate."
  (:require [org.replikativ.foerster.analysis :as a]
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

(defn- normal-score [value [mu sigma :as args]]
  (when-not (= 2 (count args)) (decline :arity {}))
  ;; Normalization constants belong to the authoritative Foerster
  ;; score. The numerical program only supplies its active derivative.
  [:sub [:mul [:literal -0.5] [:square [:div [:sub value mu] sigma]]]
   [:log sigma]])

(def ^:private laws {'normal normal-score})

(defn- factor [index [id {:keys [address kind observed dist reads]}]]
  (let [dependencies (cond-> reads (= kind :latent) (conj id))
        base {:site id :address address :dependencies dependencies}]
    (try
      (let [score (if (= :factor kind)
                    (scalar index (:expr (first (:args dist))))
                    (if-let [rule (laws (:ctor dist))]
                      (rule (scalar index (if (= kind :latent) (->Latent id) (:value observed)))
                            (mapv #(scalar index (:expr %)) (:args dist)))
                      (decline :law {:ctor (:ctor dist)})))]
        (assoc base :score score))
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
                :literal expr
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
        eligible-set (set eligible)
        rows (for [{:keys [site score dependencies]} factors
                   :when (some eligible-set dependencies)
                   :let [[expression values] (template score)]]
               {:site site :expression expression :values values})
        groups (group-by :expression rows)]
    {:status (cond (empty? eligible) :declined
                   (= eligible latent-ids) :complete
                   :else :partial)
     :addresses (mapv #(get-in graph [:sites % :address]) latent-ids)
     :coordinates (mapv index eligible)
     :refusals refused
     :batches (mapv (comp batch groups) (distinct (map :expression rows)))}))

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
