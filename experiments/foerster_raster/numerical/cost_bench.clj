(ns foerster-raster.numerical.cost-bench
  "Local JVM cost probe and paired replay check. Run on a quiet host."
  (:require [foerster-raster.numerical.geometry-bench :as geo]
            [foerster-raster.numerical.group-bench :as group]
            [foerster-raster.numerical.ordered :as raster]
            [foerster-raster.numerical.suffix-bench :as suffix]
            [foerster-raster.numerical.warmup-bench :as b]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.moves.hmc :as hmc]
            [org.replikativ.foerster.ordered.joint :as joint]))

(defn- measure [n f]
  (let [^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)]
    (dotimes [_ (min 2000 n)] (f))
    (let [runs (repeatedly 5 (fn []
                               (let [a (.getCurrentThreadAllocatedBytes bean)
                                     t (System/nanoTime)]
                                 (dotimes [_ n] (f))
                                 [(/ (double (- (System/nanoTime) t)) n)
                                  (/ (double (- (.getCurrentThreadAllocatedBytes bean) a)) n)])))]
      (zipmap [:ns :bytes] (map #(long (nth (sort (map % runs)) 2)) [first second])))))

(defn- probe [{:keys [value+grad addresses]}]
  (let [x (double-array (repeat (count addresses) 0.125))
        q (vec x)
        g #(vec (second (value+grad (double-array %))))]
    {:gradient (measure 5000 #(value+grad x))
     :identity-force (measure 1000 #(#'hmc/leapfrog identity q q 0.1 8))
     :trajectory (measure 800 #(#'hmc/leapfrog g q q 0.1 8))}))

(defn- compare-replay [compact fixture arms eps steps live?]
  (let [target (if live? (:app fixture) compact)
        kernels (mapv (fn [plan] (assoc (joint/trajectory target plan eps steps) ::b/proposals 1)) arms)
        run (fn [seed n i]
              (if live? (b/chain fixture 300 n (kernels i) seed)
                  (b/sample-chain compact 300 n (kernels i) seed)))]
    (doseq [i [0 1]] (run 2300 300 i))
    (mapv (fn [seed]
            (let [order (if (odd? seed) [1 0] [0 1])
                  pair (zipmap order (mapv #(run seed 2000 %) order))]
              (when-not (= (:draws (pair 0)) (:draws (pair 1)))
                (throw (ex-info "Seeded draws changed" {:seed seed :live? live?})))
              (mapv #(:seconds (pair %)) [0 1]))) (range 2301 2305))))

(defn- benchmark [[id model reduced y sd eps steps]]
  (let [starts (atom 0) calls (atom 0)
        app (a/application model starts calls (suffix/simulate y 2048)
                           (* sd (Math/pow (- 1.0 (/ 0.3 2048)) 2048)))
        compact (a/application reduced)
        arms (mapv #(% (geo/segments compact)) [raster/prepare-snapshot raster/prepare-scalars])
        compare! #(compare-replay compact {:app app :starts starts :calls calls} arms eps steps %)]
    (doseq [plan arms] (geo/verify-gradient! plan))
    (println id :probing)
    (let [cost (mapv probe arms)]
      (println id cost)
      [id {:cost cost :reduced (compare! false) :async (compare! true)}])))

(defn -main [& _]
  (try
    (spit "target/cost/paired.edn"
          (pr-str (into {} (map benchmark)
                        [[:hierarchy group/hierarchy geo/hierarchy 1.0 0.7 0.18 9]
                         [:shell group/shell geo/shell 8.0 2.0 0.17 8]])))
    (finally (shutdown-agents))))
