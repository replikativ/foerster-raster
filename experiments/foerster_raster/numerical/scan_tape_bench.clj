(ns foerster-raster.numerical.scan-tape-bench
  (:require [foerster-raster.numerical.ordered-test :as example]
            [foerster-raster.numerical.ordered :as raster]
            [foerster-raster.numerical.scan-tape :as tape]))

(defn segments [n]
  (#'example/fold-score example/driven-system (#'example/series n)))

(defn verify [plans]
  (doseq [n [0 1 2 32 513 4096]
          :let [regions (segments n)]
          plan plans
          :let [f (:value+grad ((:bind plan) regions))]
          q [[0.78 0.55] [-0.4 0.83] [0.0 0.0] [0.94 -0.92]]]
    (let [[v g] (#'example/driven-reference (#'example/series n) q)
          [y dy] (f (double-array q))]
      (when-not (and (= 2 (count dy)) (every? true? (map #'example/close? (cons v g) (cons y dy))))
        (throw (ex-info "Mismatch" {:n n :q q :reference [v g] :actual [y (vec dy)]}))))))

(defn measure [plans n]
  (let [regions (segments n)
        q (double-array [0.78 0.55])
        fs (mapv #(:value+grad ((:bind %) regions)) plans)
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        trial (fn [f]
                (let [bytes (.getCurrentThreadAllocatedBytes bean)
                      t (System/nanoTime)]
                  (dotimes [_ 20] (f q))
                  [(/ (- (System/nanoTime) t) 20000.0)
                   (quot (- (.getCurrentThreadAllocatedBytes bean) bytes) 20)]))]
    (dotimes [_ 500] (doseq [f fs] (f q)))
    (let [runs (vec (for [i (range 21)]
                      (if (even? i) (mapv trial fs) (vec (reverse (mapv trial (reverse fs)))))))]
      (doseq [[name samples] (map vector ["current" "tape"] (apply map vector runs))]
        (println (clojure.string/join "," (concat [name n] (map #(nth (sort %) 10) (apply map vector samples)))))
        (flush)))))

(defn run-bench [plans]
  (verify plans)
  (println "backend,steps,median_us,thread_bytes")
  (doseq [n [0 32 512 4096]] (measure plans n)))

(defn nonlinear [n]
  ;; One state, an unused coordinate and a state-dependent denominator.
  (let [z [:add [:literal 1.0] [:square [:carry 0]]]
        x [:add [:input 0] [:divide [:theta 0] z]]]
    {:size 1 :addresses [:a :unused] :columns [(double-array [0.2])]
     :body [:ordered-scan
            [:fold 0 [:states [:column 0] [:literal 0.0]]
             [:states x [:add [:carry 1] [:log z]]] 1]]
     :folds {0 {:size n :columns [(double-array (first (#'example/series n)))]}}}))

(defn verify-nonlinear []
  (let [plan (tape/prepare [(nonlinear 2)])]
    (doseq [n [1 2 37 512]
            a [-0.7 0.0 0.9]
            :let [region (nonlinear n)
                  score #(org.replikativ.foerster.ordered.numeric/interpret region [% 1.0])
                  f (:value+grad ((:bind plan) [region]))
                  [v [da db]] (f (double-array [a 1.0]))
                  diff (/ (- (score (+ a 1e-5)) (score (- a 1e-5))) 2e-5)]]
      (when-not (and (#'example/close? v (score a)) (zero? db)
                     (< (abs (- da diff)) (* 1e-6 (max 1.0 (abs diff)))))
        (throw (ex-info "Nonlinear scan mismatch" {:n n :a a :gradient da :difference diff}))))))

(defn -main [& _]
  (verify-nonlinear)
  (run-bench (mapv #(% (segments 32)) [raster/prepare-series tape/prepare]))
  (shutdown-agents))
