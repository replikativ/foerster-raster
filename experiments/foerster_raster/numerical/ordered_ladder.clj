(ns foerster-raster.numerical.ordered-ladder
  "Compile the numerical scores from Foerster's comparison ladder.
  Run with ordered.sh -m foerster-raster.numerical.ordered-ladder target/ordered-inputs.json."
  (:require [foerster-raster.numerical.ordered :as adapter]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.ordered.complete :as complete]
            [org.replikativ.foerster.ordered.dense :as dense]
            [org.replikativ.foerster.ordered.score :as score]))

(load-file "experiments/comparison/ladder/foerster.clj")

(defn- check-close [actual expected tolerance context]
  (when-not (< (abs (- actual expected)) (* tolerance (max 1.0 (abs expected))))
    (throw (ex-info "Numerical mismatch" (assoc context :actual actual :expected expected)))))

(defn- measure [f q]
  (let [x (double-array q)
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        batch (fn []
                (let [mem (.getCurrentThreadAllocatedBytes bean)
                      t (System/nanoTime)]
                  (dotimes [_ 10] (f x))
                  [(/ (- (System/nanoTime) t) 10000.0)
                   (quot (- (.getCurrentThreadAllocatedBytes bean) mem) 10)]))]
    (dotimes [_ 70] (f x))
    (nth (sort-by first (repeatedly 9 batch)) 4)))

(defn check-case [{:keys [name level args]}]
  (let [app (apply a/application (comparison.ladder/models name) args)
        {:keys [program inputs decode result] regions :segments :as plan} (complete/plan app)
        {:keys [addresses value+grad kernel-count indexed-kernel-count]} (adapter/prepare-series regions)
        dim (count addresses)
        q (mapv #(* 0.2 (Math/sin (+ 1.0 %))) (range dim))
        reference #(score/joint program inputs (zipmap addresses %))
        [v g] (value+grad (double-array q))
        h 1.0e-5
        ctx {:model name :size level}
        directions (if (<= dim 12)
                     (for [i (range dim)] (assoc (vec (repeat dim 0.0)) i 1.0))
                     (for [k [1.1 2.2 3.3]]
                       (mapv #(Math/cos (* k %)) (range dim))))]
    (when-not (and (= addresses (:addresses plan))
                   (= (result (decode q)) (:result (score/evaluate program inputs (zipmap addresses q)))))
      (throw (ex-info "Coordinate or result mismatch" ctx)))
    (let [opts {:eps 1.0e-5 :steps 1 :burn 1 :draws 2 :seed 43}
          bound (assoc plan :value+grad value+grad)
          run (dense/chain bound q opts)
          reference-result (fn [xs] (:result (score/evaluate program inputs (zipmap addresses xs))))
          expected (dense/chain (assoc bound :result reference-result) q opts)]
      (when-not (and (= 2 (count (:draws run))) (= expected run))
        (throw (ex-info "Retained draw mismatch" ctx))))
    (check-close v (reference q) 1.0e-10 ctx)
    (doseq [direction directions]
      (let [at (fn [h] (reference (mapv #(+ %1 (* h %2)) q direction)))
            expected (/ (- (at h) (at (- h))) (* 2.0 h))]
        (check-close (reduce + (map * g direction)) expected 1.0e-5 ctx)))
    (merge ctx {:dimension dim :segments (count regions) :kernels kernel-count
                :indexed indexed-kernel-count :directions (count directions)}
           (when (= level "large")
             (zipmap [:median-us :thread-bytes] (measure value+grad q))))))

(defn -main [path]
  (try
    (let [families #{"tracking" "volatility" "decay" "counts" "radon" "golf"}
          cases (filter #(families (:name %)) (comparison.ladder-inputs/read-cases path))
          expected (for [model families level ["small" "medium" "large"]] [model level])]
      (when-not (= (frequencies expected) (frequencies (map (juxt :name :level) cases)))
        (throw (ex-info "Missing or duplicate ladder cases" {})))
      (doseq [fixture cases] (prn (check-case fixture)) (flush)))
    (finally (shutdown-agents))))
