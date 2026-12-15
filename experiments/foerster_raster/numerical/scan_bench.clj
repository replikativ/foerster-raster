;; Run with ordered.sh and an absolute path to this file. Pass a JFR
;; destination as the first optional argument to sample warm allocations.
(require '[foerster-raster.numerical.ordered-test :as example]
         '[foerster-raster.numerical.ordered :as raster])

(defn segments [n]
  (#'example/fold-score example/driven-system (#'example/series n)))

(def compiled (raster/prepare-series (segments 32)))

(defn probe [n]
  (let [q (double-array [0.78 0.55])
        f (:value+grad ((:bind compiled) (segments n)))
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        trial (fn []
                (let [bytes (.getCurrentThreadAllocatedBytes bean)
                      t (System/nanoTime)]
                  (dotimes [_ 20] (f q))
                  [(/ (- (System/nanoTime) t) 20000.0)
                   (quot (- (.getCurrentThreadAllocatedBytes bean) bytes) 20)]))]
    (dotimes [_ 500] (f q))
    (let [[micros bytes] (nth (sort-by first (repeatedly 15 trial)) 7)
          [score [da db]] (f q)]
      (println (clojure.string/join "," ["raster" n micros score da db bytes])))
    f))

(let [f (last (mapv probe [32 512 4096]))]
  (when-let [file (first *command-line-args*)]
    (with-open [recording (jdk.jfr.Recording.)]
      (.withStackTrace (.with (.enable recording "jdk.ObjectAllocationSample") "throttle" "500/s"))
      (.start recording)
      (let [q (double-array [0.78 0.55])]
        (dotimes [_ 1400] (f q)))
      (.stop recording)
      (.dump recording (java.nio.file.Path/of file (make-array String 0))))))
(shutdown-agents)
