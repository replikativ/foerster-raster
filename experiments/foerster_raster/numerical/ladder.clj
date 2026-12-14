(ns foerster-raster.numerical.ladder
  (:require [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.inference.numerical.plan :as plan]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.spindel.core :refer [task]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.measure :as measure]
            [org.replikativ.foerster.benchmark-test :as harness]))

;; Load the ladder definitions with -i from the Foerster checkout.
(defn fixture [cases model size]
  (:args (first (filter #(and (= model (:name %)) (= size (:level %))) cases))))

(defn app [cases model size]
  (apply a/application (comparison.ladder/models model) (fixture cases model size)))

(defn check [model size prepared]
  (let [b (:block prepared)
        dim (block/dimension b)
        score (block/capability b :log-density)
        vg (block/capability b :value+grad)
        x (double-array (map #(* 0.1 (Math/sin %)) (range dim)))
        [v dx] (vg x nil)
        ;; Five-point stencil keeps truncation error small for steep logits.
        err (fn [i]
              (let [h 1e-4
                    f (fn [step]
                        (let [u (aclone x)]
                          (aset u i (+ (aget x i) (* step h)))
                          (score u nil)))
                    slope (/ (- (* 8.0 (- (f 1) (f -1))) (- (f 2) (f -2))) (* 12.0 h))]
                (abs (- (aget ^doubles dx i) slope))))
        ge (apply max (map err (range dim)))]
    (prn model size :score-mode (:score-mode prepared) :dimension dim :value v :gradient-error ge)
    (assert (= v (score x nil)))
    (assert (< ge 1e-5))))

(defn verify [cases model]
  (let [prepared (cpu/prepare (app cases model "small"))]
    (prn :kernels model (:kernel-count prepared))
    (check model "small" prepared)
    (doseq [size ["medium" "large"]]
      (let [bound ((:bind prepared) (app cases model size))]
        (assert (= :complete (:status bound)) (pr-str (dissoc bound :block)))
        (check model size bound)))))

(defn- block-model [b]
  (let [init (vec (repeat (block/dimension b) 0.0))]
    #(task (sample (block/block-dist b {}) :id :theta :init init))))

(defn- trial [model seed]
  (let [t (System/nanoTime)
        p (harness/run-infer seed #(infer/infer model {:method :nuts :iterations 1000 :burn 250 :chains 4 :seed seed}))
        seconds (/ (- (System/nanoTime) t) 1e9)]
    {:seconds seconds :chains (mapv (comp vec measure/get-value first) (measure/get-particles p))
     :summary (select-keys (diag/summary p first) [:mean :sd :rhat :ess-bulk])}))

(defn compare-nuts [cases]
  (let [args (fixture cases "radon" "large")
        prepared (cpu/prepare (app cases "radon" "large"))
        _ (assert (= :fused (:score-mode prepared)))
        b (:block prepared)
        density (block/capability b :log-density)
        vg (block/capability b :value+grad)
        ;; Same compiled kernels. Recompute and substitute the reference
        ;; value to isolate scoring cost and compare all retained draws.
        reference (assoc-in b [:capabilities :value+grad]
                            (fn [x fixed]
                              (let [v (density x fixed)
                                    [actual grad] (vg x fixed)]
                                (assert (= (Double/doubleToRawLongBits v)
                                           (Double/doubleToRawLongBits actual)))
                                [v grad])))
        models {:reference (block-model reference) :fused (block-model b)
                :manual (#'comparison.raster-ladder/prepare #'comparison.raster-ladder/scaled-exit-lp args)}]
    (doseq [rep (range 4)]
      (let [order (if (even? rep) [:manual :reference :fused] [:fused :reference :manual])
            runs (into {} (for [arm order]
                            (let [{:keys [seconds summary chains]} (trial (models arm) (+ 41 rep))]
                              (prn rep arm seconds summary)
                              (flush)
                              [arm chains])))]
        (assert (= (:reference runs) (:fused runs)))))))

(def waiting-times
  (a/model []
           (let [rate (sample (d/exponential 2.0) :id :rate)]
             (observe (d/exponential rate) 0.5 :id :short)
             (observe (d/exponential rate) 1.5 :id :long)
             rate)))

(defn check-positive []
  ;; Exponential prior and two waiting times give Gamma(shape=3, rate=4).
  (let [{:keys [block score-mode]} (cpu/prepare (a/application waiting-times))
        model (block-model block)
        p (harness/run-infer 71 #(infer/infer model {:method :nuts :iterations 1500 :burn 500 :chains 4 :seed 71}))
        {:keys [mean sd rhat] :as summary} (diag/summary p #(first (block/constrain block %)))]
    (prn :waiting-times score-mode (select-keys summary [:mean :sd :rhat :ess-bulk]))
    (assert (= :fused score-mode))
    (assert (< (abs (- mean 0.75)) 0.06))
    (assert (< (abs (- sd (/ (Math/sqrt 3.0) 4.0))) 0.06))
    (assert (< rhat 1.05))))

(defn -main [path]
  (try
    (let [cases (comparison.ladder-inputs/read-cases path)]
      (prn :sha256 (:fixture_sha256 (first cases)))
      (doseq [model (sort (keys comparison.ladder/models))]
        (let [p (plan/inspect (app cases model "small"))]
          (prn model (:status p) (distinct (map #(or (:reason %) (get-in % [:refusal :reason])) (:refusals p))))
          (when (#{"counts" "decay" "golf" "radon" "tracking" "volatility"} model)
            (assert (= :complete (:status p)) model))
          (when (= :complete (:status p)) (verify cases model))))
      (check-positive)
      (compare-nuts cases))
    (finally (shutdown-agents))))
