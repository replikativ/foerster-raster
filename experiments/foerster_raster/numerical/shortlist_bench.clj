(ns foerster-raster.numerical.shortlist-bench
  (:require [clojure.string :as str]
            [foerster-raster.numerical.warmup-bench :as b]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.warmup :as warm]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.trace :as trace]))

(defn joint
  "Only for this fixed pair of unconditional, unconstrained scalar sites.
  The entire displacement has symmetric density. Both sites must replay."
  [cov]
  (let [law (d/mvn [0.0 0.0] cov)]
    (assoc
     (k/kernel 1
               (fn [t context]
                 (let [delta (random/in-world-stream (:trace/world t) [::joint (:iteration context)]
                                                     #(zipmap [:x :z] (d/draw law)))]
                   (trace/mh-step t (assoc context
                                           :select (fn [_ _] {:targets #{:x :z} :log-selection (constantly 0.0)})
                                           :propose (fn [sp old]
                                                      {:value (+ (:value old) (delta (:savepoint/address sp)))
                                                       :symmetric? true}))))))
     :samples :all ::b/proposals 1)))

(defn experiment [out fixture]
  (let [{:keys [id candidates] :as f} fixture
        fit (mapv #(b/chain f 64 128 (:mh (into {} candidates)) %) [41 42])
        cov (warm/walk-covariance (mapcat :draws fit))
        all (conj candidates [:joint (joint cov)])
        choice (warm/shortlist all 2 [[43 44] 8 (partial b/chain f 48 96)]
                               [[45 46] 16 (partial b/chain f 64 192)])
        index (fn [key] (into {} (map (juxt :id identity) (key choice))))
        screen (index :screen)
        confirm (index :reports)
        cost (reduce + (map :seconds (concat fit (:screen choice) (:reports choice))))]
    (println id (:id choice) cost cov)
    (doseq [i (range 4) j (range 5)]
      (let [[method kernel] (all (mod (+ i j) 5))
            seed (+ 1001 i)
            {:keys [seconds calls draws]} (b/chain f 200 1000 kernel seed)]
        (.write out (str (str/join "\t" [(name id) (name method) (= method (:id choice))
                                         (:score (screen method)) (:score (confirm method)) cost
                                         seed seconds calls (str/join "," (map first draws))
                                         (str/join "," (map second draws))]) "\n"))
        (.flush out)))))

(defn -main []
  (let [fixtures (b/fixtures) f (first fixtures)]
    (doseq [seed [11 12] [_ kernel] (conj (:candidates f) [:joint (joint [[1 0] [0 1]])])]
      (b/chain f 100 350 kernel seed))
    (with-open [out (clojure.java.io/writer "target/shortlist.tsv")]
      (.write out "model\tmethod\tselected\tscreen\tconfirm\tcost\tseed\tseconds\tcalls\tx\tz\n")
      (doseq [fixture fixtures] (experiment out fixture))))
  (shutdown-agents))

;; Recheck the recorded choices without depending on another timing race.
(def recorded
  {:ridge [[0.5070817628241643 -0.32828019812183407]
           [-0.32828019812183407 0.41807393410912613]]
   :curved [[1.3742324389843 -0.09155953437267335]
            [-0.09155953437267335 0.7458111893341056]]
   :wells :mh})

(defn followup []
  (with-open [out (clojure.java.io/writer "target/shortlist-followup.tsv")]
    (.write out "model\tmethod\tseed\tseconds\tcalls\tx\tz\n")
    (doseq [{:keys [id candidates] :as f} (b/fixtures)
            :let [choice (recorded id)]
            :when choice
            :let [walk (:mh (into {} candidates))
                  kernel (if (= :mh choice) walk (joint choice))]]
      (b/chain f 100 350 kernel 1100)
      (doseq [seed (range 1101 1105)]
        (let [{:keys [seconds calls draws]} (b/chain f 500 4000 kernel seed)]
          (.write out (str (str/join "\t" [(name id) (if (= :mh choice) "mh" "joint") seed seconds calls
                                           (str/join "," (map first draws))
                                           (str/join "," (map second draws))]) "\n"))
          (.flush out))))))
