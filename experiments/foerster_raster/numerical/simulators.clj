(ns foerster-raster.numerical.simulators
  "Paired replay experiments. Run in a dedicated JVM only."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
            [org.replikativ.foerster.inference.numerical :as num]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :refer [task]])
  (:import [java.util.concurrent.atomic LongAdder]))

;; Each resident weighs a persistent individual preference, its neighbors'
;; previous decisions and a temporary campaign. Never mutate a saved state.
(defn- adoption [^doubles prior campaign]
  (let [n (alength prior)
        shift (double campaign)
        next (double-array n)]
    (dotimes [i n]
      (let [left (aget prior (if (zero? i) (dec n) (dec i)))
            right (aget prior (if (= i (dec n)) 0 (inc i)))
            preference (Math/sin (* 7.17 i))
            utility (+ preference shift (* 0.4 (+ left right)) (* 0.3 (aget prior i)))]
        (aset next i (if (pos? utility) 1.0 -1.0))))
    [next (/ (areduce next i total 0.0 (+ total (aget next i))) n)]))

;; Nonlinear relaxation over one sensor interval under a hidden forcing.
(defn- evolve [initial forcing]
  (let [u (double forcing)]
    (loop [i 0 x (double initial)]
      (if (= i 2048) [x x]
          (recur (inc i) (+ x (* (/ 1.0 2048) (- u x (* 0.25 (Math/tanh x))))))))))

(def cases
  [{:id :agents :ys [0.4 -0.1 0.5 0.2] :initial (double-array 8192) :step adoption}
   {:id :state :ys [-0.2 0.3 0.8 0.5 -0.2 -0.5] :initial 0.0 :step evolve}])

(defn- probability [id i prev]
  (if (= id :agents) 0.45 (cond (zero? i) 0.5 prev 0.65 :else 0.35)))

(defn- forcing [id active direction]
  (if (= id :agents)
    (if active (if direction 0.8 -0.8) 0.0)
    (if active 1.0 -1.0)))

(defn- simulator [{:keys [id initial ys step]} counters]
  (fn []
    (task
     (loop [i 0 state initial prev false forecast [] active-count 0]
       (if (= i (count ys))
         (do (deterministic (double active-count) :id :count) forecast)
         (let [active (sample (d/flip (probability id i prev)) :id [:switch i])
               direction (when (and (= id :agents) active)
                           (sample (d/flip 0.5) :id [:direction i]))
               _ (.increment ^LongAdder (counters i))
               [next y] (step state (forcing id active direction))]
           (recur (inc i) next active (conj forecast y) (+ active-count (if active 1 0)))))))))

(def calibration
  (a/model [forecast ys]
           (let [bias (sample (d/normal 0.0 1.0) :id :bias)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (+ bias (nth forecast i)) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             bias)))

;; Enumerate all latent paths outside Spindel. Integrating the shared
;; Gaussian offset yields covariance I + 11' for the observed vector.
(defn- reference [{:keys [id initial ys step]}]
  (letfn [(walk [state path forecast prior]
            (let [i (count path)]
              (if (= i (count ys))
                (let [r (map - ys forecast)
                      s (reduce + r)
                      mu (/ s (inc i))
                      ll (* -0.5 (- (reduce + (map * r r)) (* mu s)))]
                  [[path {:forecast forecast :weight (* prior (Math/exp ll))
                          :count (double (count (filter first path))) :bias mu}]])
                (let [p (probability id i (first (peek path)))
                      options (if (= id :agents)
                                [[false nil (- 1 p)] [true false (* 0.5 p)] [true true (* 0.5 p)]]
                                [[false nil (- 1 p)] [true nil p]])]
                  (mapcat (fn [[on direction prob]]
                            (let [[next y] (step state (forcing id on direction))]
                              (walk next (conj path [on direction]) (conj forecast y) (* prior prob))))
                          options)))))]
    (let [paths (into {} (walk initial [] [] 1.0))
          rows (vals paths)
          z (reduce + (map :weight rows))]
      {:paths paths :means (mapv (fn [k] (/ (reduce + (map #(* (:weight %) (k %)) rows)) z)) [:count :bias])})))

(defn- draws [posterior ys paths]
  (mapv (fn [particle scores]
          (let [path (mapv (fn [i] [(m/site-value particle [:switch i]) (m/site-value particle [:direction i])])
                           (range (count ys)))
                {:keys [forecast count]} (paths path)
                x (m/get-value particle)]
            (assert (and forecast (= forecast (m/site-value particle :forecast))
                         (= count (m/site-value particle :count)) (= x (m/site-value particle :bias))))
            (assert (= scores (into {} (map-indexed (fn [i y] [[:y i] (d/logpdf (d/normal (+ x (forecast i)) 1.0) y)]) ys))))
            [path x]))
        (m/get-contexts posterior) (diag/pointwise-log-likelihood posterior)))

(defn- record-run [file run]
  (with-open [recording (jdk.jfr.Recording. (jdk.jfr.Configuration/getConfiguration "profile"))]
    (.start recording)
    (let [result (run)]
      (.stop recording)
      (.dump recording (.toPath file))
      result)))

(defn- trial [backend {:keys [ys id] :as spec} {:keys [paths means]} n seed policy dir]
  (let [counts (mapv (fn [_] (LongAdder.)) ys)
        app (cond-> (num/after (simulator spec counts) :forecast calibration ys)
              (= policy :joint) num/joint-refresh)
        burn (quot n 4)
        opts {:method :nuts :numerical-backend backend :iterations n :burn burn :chains 4 :seed seed}
        run #(harness/run-infer seed (fn [] (infer/infer app opts)))
        ;; Test instrumentation only. The earliest site precedes all expensive work.
        bean (java.lang.management.ManagementFactory/getThreadMXBean)
        allocated (.getTotalThreadAllocatedBytes bean)
        start (System/nanoTime)
        posterior (case policy
                    :root (with-redefs-fn {#'trace/replay-origin (fn [_ _] [:switch 0])} run)
                    :profile (record-run (io/file dir (str (name id) ".jfr")) run)
                    (run))
        seconds (/ (- (System/nanoTime) start) 1e9)
        mb (/ (- (.getTotalThreadAllocatedBytes bean) allocated) 1e6)
        stages (mapv #(.sum ^LongAdder %) counts)
        summaries (mapv #(diag/summary posterior %) [:count :bias])
        samples (draws posterior ys paths)]
    (prn {:case id :policy policy :seed seed :n n :seconds seconds :mb mb :stages stages
          :exact means :means (mapv :mean summaries) :rhat (mapv :rhat summaries)
          :mcse (mapv :mcse summaries) :ess (mapv :ess-bulk summaries)})
    (flush)
    (assert (= (* 4 (- n burn)) (count samples)))
    (if (= policy :root)
      (assert (and (apply = stages) (> (first stages) (* 4 (inc n)))))
      (assert (and (apply <= stages) (= (last stages) (* 4 (inc n))))))
    (when (and dir (#{:anchored :joint} policy))
      (let [values (map (fn [[path x]] [(count (filter first path)) x]) samples)]
        (spit (io/file dir (str "foerster-" (name id) "-" (name policy) "-" seed ".json"))
              (json/write-str {:system "foerster" :case id :move policy :seed seed :seconds seconds
                               :chains (partition (- n burn) values)}))))
    (when (and (>= n 1200) (not= policy :profile))
      (doseq [[truth {:keys [mean mcse rhat]}] (map vector means summaries)]
        (assert (< (abs (- mean truth)) (* 5 mcse)))
        (assert (< rhat 1.05))))
    samples))

(defn -main [& [iterations repetitions dir]]
  (try
    (let [n (parse-long (or iterations "4000"))
          reps (parse-long (or repetitions "2"))
          pair (if dir [:anchored :joint] [:anchored :root])]
      (when dir (.mkdirs (io/file dir)))
      (doseq [spec cases]
        (let [ref (reference spec)
              backend (cpu/reusable-backend)
              run-pair (fn [n seed output]
                         (let [[left right] (if (even? seed) pair (reverse pair))
                               a (trial backend spec ref n seed left output)
                               b (trial backend spec ref n seed right output)]
                           (when-not dir
                             (assert (= a b) "Seeded draws differ between replay policies"))))]
          (run-pair (min 800 n) 41 nil)
          (doseq [seed (range 42 (+ 42 reps))]
            (run-pair n seed dir))
          (when (and dir (System/getenv "SIM_PROFILE"))
            (trial backend spec ref (min 1600 n) 44 :profile dir)))))
    (finally (shutdown-agents))))
