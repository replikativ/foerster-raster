(ns foerster-raster.numerical.paths
  "Long switching paths and paired Spindel offer experiments. Dedicated JVM only."
  (:require [foerster-raster.numerical.cpu :as cpu]
            [foerster-raster.numerical.simulators :as sims]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :as effects :refer [deterministic factor sample]]
            [org.replikativ.foerster.inference.numerical :as num]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :refer [task]]
            [org.replikativ.spindel.trace :as sp-trace])
  (:import [java.util.concurrent.atomic LongAdder]))

(def observations [-1.3 -0.7 -1.8 -0.2 0.1 1.4 1.9 0.8 1.1 0.4 -0.5 -1.6
                   -0.9 -1.2 -0.2 0.4 2.0 1.6 1.3 0.7 0.0 -0.8 -1.5 -1.2])

(defn- simulator []
  (task
   (loop [i 0 prev false path [] active 0]
     (if (= i (count observations))
       (do (deterministic (double active) :id :count) path)
       (let [z (sample (d/flip (cond (zero? i) 0.5 prev 0.88 :else 0.12)) :id [:switch i])]
         (recur (inc i) z (conj path (if z 1.15 -1.15)) (+ active (if z 1 0))))))))

;; Future likelihood ratios for a guide with the bias fixed at zero.
;; At date i, r = p(y[i:] | z[i]=true) / p(y[i:] | z[i]=false).
(defn- guide [ys]
  (loop [ys (rseq ys) future 1.0 rows ()]
    (if-let [y (first ys)]
      (let [r (* future (Math/exp (* 2.3 y)))
            row (into {} (for [[prev p] [[nil 0.5] [false 0.12] [true 0.88]]]
                           (let [q (/ (* p r) (+ (- 1.0 p) (* p r)))]
                             (assert (< 0.0 q 1.0))
                             [prev [(d/flip p) (d/flip q)]])))]
        (recur (next ys) (/ (+ 0.12 (* 0.88 r)) (+ 0.88 (* 0.12 r))) (conj rows row)))
      (vec rows))))

(defn- guided-factory [ys]
  (let [rows (guide ys)]
    (fn []
      (task
       (loop [i 0 prev nil path [] active 0 correction 0.0]
         (if (= i (count rows))
           (do (factor correction)
               (deterministic (double active) :id :count)
               path)
           (let [[prior q] (get (rows i) prev)
                 z (sample q :id [:switch i])]
             (recur (inc i) z (conj path (if z 1.15 -1.15)) (+ active (if z 1 0))
                    (+ correction (- (d/logpdf prior z) (d/logpdf q z)))))))))))

;; At fixed count, sum(y - forecast) is known. Integrate the shared N(0,1)
;; offset after the forward recursion over [last regime, count].
(defn reference [ys]
  (let [n (count ys)
        table (reduce (fn [states y]
                        (reduce (fn [out [[[prev k] w] z]]
                                  (let [p (cond (nil? prev) 0.5 (= prev z) 0.88 :else 0.12)
                                        r (- y (if z 1.15 -1.15))]
                                    (update out [z (if z (inc k) k)] (fnil + 0.0)
                                            (* w p (Math/exp (* -0.5 r r))))))
                                {} (for [entry states z [false true]] [entry z])))
                      {[nil 0] 1.0} ys)
        rows (for [[[_ k] w] table
                   :let [s (- (reduce + ys) (* 1.15 (- (* 2 k) n)))
                         mu (/ s (inc n))]]
               [(* w (Math/exp (* 0.5 mu s))) k mu])
        z (reduce + (map first rows))]
    (mapv (fn [i] (/ (reduce + (map #(* (first %) (% i)) rows)) z)) [1 2])))

(defn- trial [backend move n seed]
  (let [factory (if (= move :guided) (guided-factory observations) simulator)
        base (num/after factory :forecast sims/calibration observations)
        app (case move :single base (:joint :guided) (num/joint-refresh base)
                  :window (num/window-refresh base 4))
        opts {:method :nuts :numerical-backend backend :iterations n :chains 4 :seed seed :burn (quot n 4)}
        bean (java.lang.management.ManagementFactory/getThreadMXBean)
        before (.getTotalThreadAllocatedBytes bean)
        start (System/nanoTime)
        posterior (harness/run-infer seed #(infer/infer app opts))
        seconds (/ (- (System/nanoTime) start) 1e9)
        mb (/ (- (.getTotalThreadAllocatedBytes bean) before) 1e6)
        samples (m/get-contexts posterior)
        summaries (mapv #(diag/summary posterior %) [:count :bias])]
    (assert (= (count samples) (* 4 (- n (quot n 4)))))
    (prn {:move move :n n :seed seed :seconds seconds :mb mb
          :means (mapv :mean summaries) :rhat (mapv :rhat summaries)
          :ess (mapv :ess-bulk summaries) :mcse (mapv :mcse summaries)})
    (flush)
    (mapv (fn [p scores]
            (let [forecast (m/site-value p :forecast)
                  b (m/get-value p)]
              (assert (= b (m/site-value p :bias)))
              (assert (= (double (count (filter pos? forecast))) (m/site-value p :count)))
              (doseq [[i y] (map-indexed vector observations)]
                (assert (= (forecast i) (if (m/site-value p [:switch i]) 1.15 -1.15)))
                (assert (= (scores [:y i]) (d/logpdf (d/normal (+ b (forecast i)) 1.0) y))))
              [forecast b]))
          samples (diag/pointwise-log-likelihood posterior))))

(defn- compare-offers [backend n seed]
  (let [dispatch sp-trace/prepared-op
        hits (LongAdder.)
        reexecute trace/reexecute
        run (fn [enabled]
              (effects/install-inline-observations!
               (when enabled
                 (fn [w site payload address]
                   (let [result (dispatch w site payload address)]
                     (when (= :value (first result)) (.increment hits))
                     result))))
              ;; Ask for the same guarded offer on NUTS write-back as on MH.
              (with-redefs [trace/reexecute
                            (fn [t targets move opts]
                              (reexecute t targets move (assoc opts ::trace/inline-observations? enabled)))]
                (prn :offers enabled)
                (trial backend :window n seed)))
        a (run (even? seed))
        b (run (odd? seed))]
    (assert (= a b))
    (assert (pos? (.sum hits)))
    (prn :inlined (.sum hits))))

(defn -main [& [iterations repetitions mode]]
  (try
    (let [backend (cpu/reusable-backend)
          n (parse-long (or iterations "2400"))
          reps (parse-long (or repetitions "2"))]
      (prn :reference (reference observations))
      (trial backend :single 120 41)
      (doseq [seed (range 42 (+ 42 reps))]
        (case mode
          "offers" (compare-offers backend n seed)
          "guided" (trial backend :guided n seed)
          (doseq [move (if (even? seed) [:single :joint :window] [:window :joint :single])]
            (trial backend move n seed)))))
    (finally (shutdown-agents))))
