(require '[kettle-and-pine.core :as k] '[org.replikativ.marketing.model :as model]
         '[org.replikativ.foerster.block :as block] '[clojure.data.json :as json])
(let [f (k/read-fixture "staggered") m (k/build f)
      evaluate (block/capability (model/inference-block m :aot) :value+grad)
      ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)]
  (doseq [n [130 100 1000 10000 100000]]
    (let [training (reduce #(update %1 %2 (fn [xs] (vec (take n (cycle xs))))) (:training f) [:x :controls :y])
          inputs (:inputs (model/prepare (:spec f) (assoc training :time-index (vec (range n)))))
          pts (mapv double-array (:unconstrained-points f))
          iters (max 1 (quot 2500 n))
          run #(evaluate (first pts) inputs)
          batch (fn [] (let [before (.getCurrentThreadAllocatedBytes bean) t (System/nanoTime)]
                         (dotimes [_ iters] (run))
                         [(/ (- (System/nanoTime) t) 1000.0 iters) (quot (- (.getCurrentThreadAllocatedBytes bean) before) iters)]))]
      (dotimes [_ (if (= n 130) 800 3)] (run))
      (println "ROW" (json/write-str {:n n :measure (nth (sort-by first (repeatedly 9 batch)) 4)
                                      :results (mapv (fn [q] (let [[s g] (evaluate q inputs)] [s (vec g)])) pts)}))
      (flush))))
(shutdown-agents)
