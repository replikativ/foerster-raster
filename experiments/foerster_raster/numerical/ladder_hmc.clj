(ns foerster-raster.numerical.ladder-hmc
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [foerster-raster.numerical.ordered :as adapter]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.ordered.dense :as dense]))

(load-file "experiments/comparison/ladder/foerster.clj")

(defn- seconds [start] (/ (- (System/nanoTime) start) 1.0e9))

(defn- run-case [out {:keys [name level args fixture_sha256]} [eps steps] cfg]
  (let [start (System/nanoTime)
        app (apply a/application (comparison.ladder/models name) args)
        plan (dense/prepare app adapter/prepare-series {})
        dim (count (:addresses plan))
        initial (vec (repeat dim 0.0))
        [score grad] ((:value+grad plan) (double-array initial))
        build (seconds start)
        opts {:steps steps :eps eps :burn (cfg "burn") :draws (cfg "draws")}
        warm-start (System/nanoTime)
        _ (dense/chain plan initial (assoc opts :seed 42 :burn 0 :draws 150))
        warm (seconds warm-start)
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)]
    (doseq [seed (cfg "seeds")]
      (let [before (.getCurrentThreadAllocatedBytes bean)
            t (System/nanoTime)
            run (dense/chain plan initial (assoc opts :seed seed))
            elapsed (seconds t)
            bytes (- (.getCurrentThreadAllocatedBytes bean) before)]
        (.write out (str (json/write-str (merge run {:name name :level level :seed seed :eps eps
                                                     :steps steps :build build :warm warm :seconds elapsed
                                                     :fixture_sha256 fixture_sha256 :bytes bytes
                                                     :score score :grad (vec grad)})) "\n"))
        (.flush out)
        (println name level seed elapsed (:accepted run))))))

(defn -main [path config dst & names]
  (try
    (let [cfg (json/read-str (slurp config))]
      (with-open [out (io/writer dst)]
        (doseq [{:keys [name level] :as fixture} (comparison.ladder-inputs/read-cases path)
                :let [spec (get-in cfg ["models" name])]
                :when (and spec (or (empty? names) ((set names) (str name "-" level))))]
          (run-case out fixture (spec ({"small" 0 "medium" 1 "large" 2} level))
                    (merge cfg (get-in cfg ["extended" (str name "-" level)]))))))
    (finally (shutdown-agents))))
