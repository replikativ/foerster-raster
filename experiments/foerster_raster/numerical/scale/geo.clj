(require '[org.replikativ.marketing.hierarchy :as geo]
         '[org.replikativ.marketing.model :as model]
         '[org.replikativ.foerster.block :as block]
         '[clojure.data.json :as json])
(def groups (mapv #(str "g" %) (range 8)))
(def spec (geo/specification {:groups groups :channels [:tv :search] :controls [:trend] :l-max 4
                              :scaling {:channel [2.0 3.0] :target 2.0}}))
(defn panel [g t]
  (let [j (map #(+ (* 3 g) %) (range t))]
    {:x (mapv #(vector (/ (mod % 7) 5.0) (/ (mod % 11) 10.0)) j)
     :controls (mapv #(vector (/ (mod % 5) 10.0)) j)
     :y (mapv #(+ 0.5 (/ (mod % 13) 20.0)) j)}))
(defn prepared [n]
  (geo/prepare spec {:panels (zipmap groups (map #(panel % (quot n 8)) (range 8)))}))
(let [m (geo/build (prepared 1040))
      evaluate (block/capability (model/inference-block m :aot) :value+grad)
      ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)]
  (doseq [n [1040 10000 100000]]
    (let [inputs (:inputs (prepared n))
          pts (mapv (fn [offset]
                      (double-array (concat [0.35 0.65 2.0 1.3 -0.6 -0.9 0.25 0.35]
                                            (map #(+ offset (/ (- % 8) 10.0)) (range 16))
                                            (repeat 8 0.5) (repeat 8 0.15) [0.15]))) [0.0 0.3])
          iters (max 1 (quot 2500 n))
          run #(evaluate (first pts) inputs)
          batch (fn [] (let [before (.getCurrentThreadAllocatedBytes bean) t (System/nanoTime)]
                         (dotimes [_ iters] (run))
                         [(/ (- (System/nanoTime) t) 1000.0 iters) (quot (- (.getCurrentThreadAllocatedBytes bean) before) iters)]))]
      (dotimes [_ (if (= n 1040) 80 3)] (run))
      (println "ROW" (json/write-str {:n n :measure (nth (sort-by first (repeatedly 9 batch)) 4)
                                      :results (mapv (fn [q] (let [[s g] (evaluate q inputs)] [s (vec g)])) pts)}))
      (flush))))
(shutdown-agents)
