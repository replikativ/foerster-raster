(ns foerster-raster.numerical.laws
  "Derivative objectives for resolved Foerster constructors. Each rule
  receives scalar IR and may decline for a particular observation.
  Constants independent of all coordinates can be dropped here only.")

(defn- normal [value [mu sigma]]
  [:sub [:mul [:literal -0.5] [:square [:div [:sub value mu] sigma]]]
   [:log sigma]])

(defn- count-value? [[op x]]
  (and (= :data op) (<= 0.0 x) (== (Math/rint x) x)))

(defn- binomial-logit [k [n eta]]
  (when (and (count-value? n) (count-value? k) (<= (second k) (second n)))
    ;; Separate tails avoid cancellation when every trial succeeds.
    [:neg [:add [:mul k [:softplus [:neg eta]]]
           [:mul [:sub n k] [:softplus eta]]]]))

(defn- poisson [k [rate]]
  (when (count-value? k)
    [:sub [:mul k [:log rate]] rate]))

(defn- exponential [[op x :as value] [rate]]
  (when (and (= :data op) (<= 0.0 x))
    [:sub [:log rate] [:mul rate value]]))

;; A likelihood rule alone never authorizes a latent parameterization.
(def capabilities
  {'normal {:arity 2 :observed normal :latent normal}
   'binomial-logit {:arity 2 :observed binomial-logit}
   'bernoulli-logit {:arity 1 :observed (fn [k [eta]] (binomial-logit k [[:data 1.0] eta]))}
   'poisson {:arity 1 :observed poisson}
   'exponential {:arity 1 :observed exponential}})
