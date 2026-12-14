;; clojure -M allocations.clj agents.jfr state.jfr
(require '[clojure.string :as str])
(import '[jdk.jfr.consumer RecordingFile])
(defn owner [frame]
  (let [class (.. frame getMethod getType getName)]
    (when (re-find #"^(org.replikativ|foerster_raster|raster\.|is.simm)" class)
      (-> class (str/replace #"^org.replikativ\." "")
          (str/replace #"__\d+" "") (str/split #"\$" 3)
          (->> (take 2) (str/join "/"))))))

(defn category [site]
  (cond
    (nil? site) :other
    (re-find #"simulators/(adoption|evolve)" site) :simulator
    (str/starts-with? site "spindel") :spindel
    (str/starts-with? site "foerster.proposal/") :proposal
    (str/starts-with? site "foerster.random/") :random
    (re-find #"foerster\.(runtime|effects)" site) :trace
    (re-find #"foerster\.inference\.numerical/(projection|check_scores)" site) :verification
    (re-find #"foerster\.(block|moves.nuts|inference.numerical)|raster" site) :numerical
    :else :other))

(defn report [file]
  (with-open [r (RecordingFile. (.toPath (clojure.java.io/file file)))]
    (loop [skipped 0 weights {} samples 0]
      (if (.hasMoreEvents r)
        (let [e (.readEvent r)]
          (if (= "jdk.ObjectAllocationSample" (.. e getEventType getName))
            (let [weight (.getLong e "weight")]
              ;; Drop the multi-GB carrier start weights in these short runs.
              ;; Virtual thread IDs cannot identify an initial carrier sample.
              (if (< weight 1000000000)
                (let [site (some owner (some-> e .getStackTrace .getFrames))]
                  (recur skipped (update weights site (fnil + 0) weight) (inc samples)))
                (recur (inc skipped) weights samples)))
            (recur skipped weights samples)))
        (let [total (reduce + (vals weights))
              percent (fn [m] (mapv (fn [[k v]] [k (/ (Math/round (* 1000.0 (/ v total))) 10.0)])
                                    (sort-by val > m)))]
          (prn file samples skipped (/ total 1e6))
          (prn (percent (reduce-kv #(update %1 (category %2) (fnil + 0) %3) {} weights)))
          (prn (take 20 (percent weights))))))))
(doseq [file *command-line-args*] (report file))
