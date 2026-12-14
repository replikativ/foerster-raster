(ns foerster-raster.numerical.coverage
  "Run after loading the independent comparison.generalization fixtures."
  (:require [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]))

(def robust
  (a/model []
           (let [x (sample (d/normal 0.0 1.0) :id :x)]
             (observe (d/student-t 4.0 x 1.0) 2.0 :id :y)
             x)))

(def unknown-scale
  (a/model []
           (let [mu (sample (d/normal 0.0 1.0) :id :mu)
                 sigma (sample (d/exponential 1.0) :id :sigma)]
             (observe (d/normal mu sigma) 1.0 :id :y)
             (observe (d/normal mu sigma) -1.0 :id :z)
             mu)))

(def partial-law
  (a/model []
           (let [a (sample (d/normal 0.0 1.0) :id :a)
                 b (sample (d/normal a 1.0) :id :b)]
             (observe (d/laplace a 1.0) 0.0 :id :a-obs)
             (observe (d/normal b 1.0) 1.0 :id :b-obs)
             b)))

(defn- elapsed [start] (/ (- (System/nanoTime) start) 1e9))

(defn- run-case [id app truth]
  (let [backend (cpu/reusable-backend
                 (fn [batches]
                   (let [start (System/nanoTime)
                         plan (cpu/backend batches)]
                     (prn id :compile-seconds (elapsed start))
                     plan)))
        opts {:method :nuts :numerical-backend backend :chains 4 :iterations 1000 :burn 250}
        plan (infer/explain-inference app opts)]
    (prn id (select-keys plan [:status :score-mode :refusals]))
    (assert (= (get {:mixed :partial :student-t :declined :branching :declined} id :complete)
               (:status plan)) (str id " unexpected plan " plan))
    (when (= :complete (:status plan))
      (doseq [rep (range 4)]
        (let [start (System/nanoTime)
              p (harness/run-infer (+ 51 rep) #(infer/infer app (assoc opts :seed (+ 51 rep))))
              seconds (elapsed start)
              {:keys [mean rhat ess-bulk sd]} (diag/summary p identity)
              trace (m/get-trace (first (m/get-contexts p)))
              rows (diag/pointwise-log-likelihood p)]
          (assert (= (:chain-lengths p) [750 750 750 750]))
          (assert (= (set (:addresses plan)) (set (keys trace))))
          (assert (and (= 3000 (count rows)) (seq (first rows))))
          (assert (< (abs (- mean truth)) 0.15) (str id " expected " truth ", got " mean))
          (prn id rep {:seconds seconds :mean mean :truth truth :sd sd :rhat rhat :ess-s (/ ess-bulk seconds)})
          (flush))))))

(defn -main [& [mode]]
  (try
    (if (= "scale" mode)
      (doseq [[id n app truth] (comparison.generalization/scale-cases)]
        (run-case (keyword (str (name id) "-" n)) app truth))
      (do
        (doseq [[id model args [truth]] (comparison.generalization/panel)]
          (run-case id (apply a/application model args) truth))
        (doseq [[id model] [[:unknown-scale unknown-scale] [:student-t robust] [:mixed partial-law]]]
          (run-case id (a/application model) 0.0))))
    (finally (shutdown-agents))))
