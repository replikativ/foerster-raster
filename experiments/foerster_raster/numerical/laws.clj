(ns foerster-raster.numerical.laws
  "Derivative objectives for resolved Foerster constructors. Each rule
  receives scalar IR and may decline for a particular observation.
  Only rules with an exact-score contract may supply the joint."
  (:require [org.replikativ.foerster.dist :as dist]))

(defn- normal [value [mu sigma]]
  ;; Preserve the library's multiplication and subtraction order, including
  ;; the normalization constant. Nonfinite results require library validation.
  [:sub [:sub [:scaled-square [:data -0.5] [:div [:sub value mu] sigma]] [:log sigma]]
   [:data (* 0.5 (Math/log (* 2.0 Math/PI)))]])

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
  (when (or (= :theta op) (and (= :data op) (<= 0.0 x)))
    [:sub [:log rate] [:mul rate value]]))

(defn- zero-inflated [[op x :as value] [[p-op p] base]]
  ;; At zero the two masses compete. A derivative objective with an
  ;; omitted normalizer cannot stand in for the exact log mass here.
  (when (and (= :data p-op) (< 0.0 p 1.0) (= :data op))
    (if (zero? x)
      (when-let [mass (:log-mass-zero base)]
        (when-let [z (mass (:args base))]
          ;; log(p + (1-p)*exp(z)), omitting the fixed log(p).
          [:softplus [:add [:data (- (Math/log1p (- p)) (Math/log p))] z]]))
      ((:observed base) value (:args base)))))

(defn- binomial-zero [[n eta]]
  (when (count-value? n)
    [:neg [:mul n [:softplus eta]]]))

;; Exact rules must preserve validation. Invalid means or rates must
;; make the objective nonfinite so the reference scorer can diagnose it.
;; A substituted constructor may introduce other validation or effects.
(defn- unchanged [v]
  (let [original @v]
    #(identical? original @v)))

;; A likelihood rule alone never authorizes a latent parameterization.
(def capabilities
  {'normal {:params [:scalar :scalar] :observed normal :latent normal :support :real
            :standard? (unchanged #'dist/normal)
            :exact-score? (fn [[_ [op sigma]]] (and (= op :data) (pos? sigma)))}
   'binomial-logit {:params [:scalar :scalar] :observed binomial-logit
                    :log-mass-zero binomial-zero}
   'bernoulli-logit {:params [:scalar] :observed (fn [k [eta]] (binomial-logit k [[:data 1.0] eta]))
                     :log-mass-zero (fn [[eta]] [:neg [:softplus eta]])}
   'poisson {:params [:scalar] :observed poisson :log-mass-zero (fn [[rate]] [:neg rate])}
   'exponential {:params [:scalar] :observed exponential :latent exponential :support :positive
                 :standard? (unchanged #'dist/exponential) :exact-score? (constantly true)}
   'zero-inflated {:params [:scalar :law] :observed zero-inflated}})
