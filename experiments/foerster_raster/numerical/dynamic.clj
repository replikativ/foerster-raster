(ns foerster-raster.numerical.dynamic
  "A variable number of upstream choices feeding one fixed conditional."
  (:require [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
            [org.replikativ.foerster.inference.numerical :as numerical]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.spindel.core :refer [task]]))

(def terminal
  (a/model [forecast observation]
           (let [x (sample (d/normal (nth forecast 0) 1.0) :id :x)]
             (observe (d/normal x 1.0) observation :id :y)
             x)))

(defn trial [backend seed]
  (let [calls (atom 0)
        simulator (fn [] (task (let [z (sample (d/flip 0.4) :id :strategy)
                                     u (when z (sample (d/flip 0.5) :id :extra))]
                                 (deterministic (if z 1.0 0.0) :id :active)
                                 (swap! calls inc)
                                 [(if z (if u 1.0 -1.0) 0.0)])))
        app (numerical/after simulator :forecast terminal 0.0)
        opts {:method :nuts :numerical-backend backend :iterations 2400 :burn 400 :chains 4 :seed seed}
        start (System/nanoTime)
        p (harness/run-infer seed #(infer/infer app opts))
        seconds (/ (- (System/nanoTime) start) 1e9)
        branch (diag/summary p :active)
        x (diag/summary p :x)
        particles (m/get-contexts p)
        w (* 0.4 (Math/exp -0.25))
        exact (/ w (+ 0.6 w))
        groups (group-by #(first (m/site-value % :forecast)) particles)
        means (into {} (for [[mu ps] groups] [mu (/ (reduce + (map m/get-value ps)) (count ps))]))]
    (prn seed {:seconds seconds :forecasts @calls :exact exact :conditional-means means
               :branch (select-keys branch [:mean :rhat :mcse :ess-bulk])
               :x (select-keys x [:mean :rhat :mcse :ess-bulk])})
    (flush)
    (assert (= 8000 (count particles)))
    (assert (<= 2 @calls (* 4 2401)))
    (assert (= #{-1.0 0.0 1.0} (set (keys groups))))
    (assert (every? (fn [[mu mean]] (< (abs (- mean (* 0.5 mu))) 0.15)) means))
    (assert (< (abs (- exact (:mean branch))) 0.05))
    (assert (every? #(< (:rhat %) 1.02) [branch x]))
    (assert (every? (fn [p]
                      (let [z (m/site-value p :strategy)
                            u (m/site-value p :extra)]
                        (and (= z (some? u))
                             (= [(if z (if u 1.0 -1.0) 0.0)] (m/site-value p :forecast))
                             (= (m/get-value p) (m/site-value p :x))))) particles))
    (assert (= (mapv #(hash-map :y (d/logpdf (d/normal (m/get-value %) 1.0) 0.0)) particles)
               (diag/pointwise-log-likelihood p)))))

(defn -main [& _]
  (try
    (let [compiles (atom 0)
          backend (cpu/reusable-backend #(do (swap! compiles inc) (cpu/backend %)))]
      (doseq [seed [42 43 44 45]] (trial backend seed))
      (assert (= 1 @compiles)))
    (finally (shutdown-agents))))
