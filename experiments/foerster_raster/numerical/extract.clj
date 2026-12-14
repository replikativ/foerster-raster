(ns foerster-raster.numerical.extract
  "Run ordinary addressed applications through automatic conditional extraction."
  (:require [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]))

(def switching
  (a/model [ys]
           (let [z (sample (d/flip 0.4) :id :strategy)
                 b (sample (d/normal 0.0 1.0) :id :bias)]
             (observe (d/normal (+ b (if z 0.3 -0.4)) 1.0) (nth ys 0) :id [:y 0])
             (observe (d/normal (+ b (if z -0.1 0.1)) 1.0) (nth ys 1) :id [:y 1])
             (observe (d/normal (+ b (if z 0.4 0.2)) 1.0) (nth ys 2) :id [:y 2])
             (observe (d/normal (+ b (if z 0.1 0.0)) 1.0) (nth ys 3) :id [:y 3])
             [z b])))

(def coupled
  (a/model []
           (let [x (sample (d/normal 0.0 1.0) :id :x)
                 z (sample (d/flip 0.4) :id :strategy)
                 y (sample (d/normal x 1.0) :id :y)]
             (observe (d/normal (+ y (if z 1.0 -1.0)) 1.0) 0.0 :id :obs)
             [z x y])))

(def positive
  (a/model []
           (let [z (sample (d/flip 0.4) :id :strategy)
                 x (sample (d/exponential (if z 2.0 1.0)) :id :rate)]
             (observe (d/exponential x) 1.0 :id :waiting)
             [z x])))

(defn- observed-scores [id [z x y]]
  (case id
    :positive {:waiting (d/logpdf (d/exponential x) 1.0)}
    :coupled {:obs (d/logpdf (d/normal (+ y (if z 1.0 -1.0)) 1.0) 0.0)}
    :switch (let [shifts (if z [0.3 -0.1 0.4 0.1] [-0.4 0.1 0.2 0.0])]
              (into {} (map-indexed (fn [i obs] [[:y i] (d/logpdf (d/normal (+ x (shifts i)) 1.0) obs)])
                                    [0.6 -0.5 0.2 0.8])))))

(defn- trial [id app addresses truth method backend seed]
  (let [opts (merge {:method method :iterations 1200 :chains 4 :burn 300 :seed seed}
                    (if (= method :nuts) {:numerical-backend backend} {:execution :trace :step-size 0.9}))
        start (System/nanoTime)
        p (harness/run-infer seed #(infer/infer app opts))
        seconds (/ (- (System/nanoTime) start) 1e9)
        summaries (mapv (fn [i] (diag/summary p #(if (zero? i) (if (first %) 1.0 0.0) (nth % i))))
                        (range (count truth)))
        means (mapv :mean summaries)]
    (prn id method seed {:seconds seconds :means means :truth truth :rhat (mapv :rhat summaries)
                         :ess-s (mapv #(/ (:ess-bulk %) seconds) summaries)})
    (flush)
    (assert (= [900 900 900 900] (:chain-lengths p)))
    (assert (every? (fn [particle] (= (m/get-value particle) (mapv #(m/site-value particle %) addresses)))
                    (m/get-contexts p)))
    (assert (= (mapv #(observed-scores id (m/get-value %)) (m/get-contexts p))
               (diag/pointwise-log-likelihood p)))
    (when (= method :nuts)
      (assert (every? #(< (abs %) 0.13) (map - means truth))))))

(defn -main [& _]
  (try
    (doseq [[id app addresses truth]
            [[:switch (a/application switching [0.6 -0.5 0.2 0.8]) [:strategy :bias]
              [0.5191243886490708 0.1569400978161487]]
             [:coupled (a/application coupled) [:strategy :x :y] [0.4 (/ 0.2 3) (/ 0.4 3)]]
             [:positive (a/application positive) [:strategy :rate]
              (let [p (/ (* 0.4 2/9) (+ (* 0.4 2/9) (* 0.6 1/4)))] [p (- 1.0 (/ p 3))])]]]
      (let [compiles (atom 0)
            backend (cpu/reusable-backend #(do (swap! compiles inc) (cpu/backend %)))
            plan (infer/explain-inference app {:method :nuts :numerical-backend backend})]
        (prn id plan)
        (assert (= [:strategy] (:remaining plan)))
        (assert (= (vec (rest addresses)) (:addresses plan)))
        (doseq [seed [42 43 44 45]
                method (if (even? seed) [:rmh :nuts] [:nuts :rmh])]
          (trial id app addresses truth method backend seed))
        (assert (= 1 @compiles))))
    (finally (shutdown-agents))))
