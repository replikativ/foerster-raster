(ns foerster-raster.numerical.ordered-bench
  "Fixed-step HMC on the same full and collapsed targets as ordered_bench.py."
  (:require [clojure.string :as str]
            [foerster-raster.numerical.ordered :as raster]
            [foerster-raster.numerical.ordered-test :refer [hierarchical]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.effects :refer [sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.score :as score]
            [org.replikativ.spindel.core :as sp :refer [task]]))

(defn- chain [target init eps iterations seed]
  (let [root (sp/world)]
    (try
      (sp/with-world root
        (let [model #(task (sample target :id :block :init init))
              kernel (k/hmc-kernel iterations {:step-size eps :steps 8 :samples :all :burn 200})
              result (sp/value (infer/kernel-infer model kernel 1 {:seed seed}) 120000 ::timeout)]
          (when (= ::timeout result) (throw (ex-info "HMC timeout" {})))
          (mapv (comp first m/get-value first) (m/get-particles result))))
      (finally
        (sp/release-world! root)
        (sp/await-complete root)))))

(defn run [marginal?]
  (let [ys (mapv #(+ 0.5 (* 0.25 (- (mod % 7) 3))) (range 64))
        program (score/lower (anf/prepare hierarchical) (when marginal? :x))
        region (numeric/specialize program [ys (vec (repeat 64 1.0))])
        compiled (raster/prepare region)
        target (raster/block-dist compiled)
        init (mapv (constantly 0.0) (:addresses compiled))
        theta (double-array init)
        vg (:value+grad compiled)
        simulate (partial chain target init (if marginal? 0.2 0.1))]
    (println :marginal marginal? (update (vec (vg theta)) 1 vec))
    (dotimes [_ 10000] (vg theta))
    (let [start (System/nanoTime)]
      (dotimes [_ 20000] (vg theta))
      (println :us-per-eval (/ (- (System/nanoTime) start) 2.0e7)))
    (simulate 300 76)
    (let [start (System/nanoTime)
          chains (mapv #(simulate 1200 %) [77 78])
          seconds (/ (- (System/nanoTime) start) 1.0e9)]
      (println :seconds seconds :draws (mapv count chains))
      (spit (str "target/ordered-" (if marginal? 1 0) ".json")
            (str "[" seconds ",[" (str/join "," (map #(str "[" (str/join "," %) "]") chains)) "]]")))))

(defn -main [& _]
  (run false)
  (run true)
  (shutdown-agents))
