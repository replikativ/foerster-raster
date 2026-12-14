(ns foerster-raster.numerical.ladder
  (:require [foerster-raster.numerical.cpu :as cpu]
            [foerster-raster.numerical.plan :as plan]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.effects :refer [sample]]
            [org.replikativ.spindel.core :refer [task]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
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
    (prn model size :dimension dim :value v :gradient-error ge)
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

(defn compare-nuts [cases]
  (let [args (fixture cases "radon" "large")
        b (:block (cpu/prepare (app cases "radon" "large")))
        dim (block/dimension b)
        auto #(task (sample (block/block-dist b {}) :id :theta :init (vec (repeat dim 0.0))))
        manual (#'comparison.raster-ladder/prepare #'comparison.raster-ladder/scaled-exit-lp args)]
    (doseq [rep (range 4) arm (if (even? rep) [:manual :auto] [:auto :manual])]
      (let [model (if (= arm :auto) auto manual)
            seed (+ 41 rep)
            t (System/nanoTime)
            p (harness/run-infer seed #(infer/infer model {:method :nuts :iterations 1000 :burn 250 :chains 4 :seed seed}))
            seconds (/ (- (System/nanoTime) t) 1e9)]
        (prn rep arm seconds (select-keys (diag/summary p first) [:mean :sd :rhat :ess-bulk]))
        (flush)))))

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
      (compare-nuts cases))
    (finally (shutdown-agents))))
