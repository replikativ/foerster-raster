(ns foerster-raster.numerical.chain-bench
  (:require [clojure.string :as str]
            [foerster-raster.numerical.geometry-bench :as geometry]
            [foerster-raster.numerical.ordered :as raster]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.ordered.dense :as dense]))

(def regression
  (a/model [xs ys]
           (let [u (sample (d/normal 0 1) :id :u)
                 v (sample (d/normal 0 1) :id :v)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/bernoulli-logit (+ u (* v (nth xs i)))) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [u v])))

(def robust
  (a/model [ys]
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/cauchy x 0.75) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [x])))

(defn logistic [n]
  (a/application regression
                 (mapv #(- (* 0.125 (mod % 17)) 1.0) (range n))
                 (mapv #(if (< (mod (* % 37) 101) (+ 25 (* 3 (mod % 17)))) 1 0) (range n))))

(def cases
  [[:hierarchy (a/application geometry/hierarchy) 0.18 9]
   [:shell (a/application geometry/shell) 0.17 8]
   [:logistic32 (logistic 32) 0.13 6]
   [:logistic512 (logistic 512) 0.035 6]
   [:robust (a/application robust [-0.4 0.0 0.4 0.55 0.65 1.1 9.0]) 0.15 6]])

(defn run [out [id app eps steps] mode backend]
  (let [start (System/nanoTime)
        long? (#{:plate6 :plate3} mode)
        plan (dense/prepare app backend {:noncenter? (= mode :noncentered)})
        build (/ (- (System/nanoTime) start) 1e9)
        chain (fn [seed n]
                (let [rng (java.util.Random. (long seed))
                      initial (mapv (fn [_] (.nextGaussian rng)) (:addresses plan))]
                  (dense/chain plan initial {:seed seed :eps eps :steps steps :burn (if long? 800 300) :draws n})))]
    (geometry/verify-gradient! plan)
    (println id mode build (:noncentered plan))
    (chain 56 400)
    (doseq [seed (if long? (range 1501 1505) (range 1401 1405))]
      (let [t (System/nanoTime)
            {:keys [accepted draws]} (chain seed (if long? 8000 2000))
            seconds (/ (- (System/nanoTime) t) 1e9)]
        (.write out (str (str/join "\t" [(name id) (name mode) seed build seconds accepted
                                         (str/join "," (mapcat identity draws))]) "\n"))
        (.flush out)))))

(defn- reusable [compile!]
  ;; Each benchmark family shares one verified layout. A different layout
  ;; must fail here, never silently run a previous binding's score.
  (let [binder (volatile! nil)]
    (fn [segments]
      (if-let [bind @binder]
        (bind segments)
        (let [plan (compile! segments)]
          (vreset! binder (:bind plan))
          plan)))))

(defn -main [& [mode]]
  (let [path (case mode "followup" "plate-long" "plate" "plate" nil "dense")
        compile! (if mode raster/prepare-scalar-series raster/prepare-series)
        regression-backend (reusable compile!)]
    (with-open [out (clojure.java.io/writer (str "target/cost/" path ".tsv"))]
      (.write out "model\tmethod\tseed\tbuild\tseconds\taccepted\tdraws\n")
      (doseq [[id :as spec] cases]
        (cond
          (= mode "followup")
          (when (= id :robust)
            (let [backend (reusable compile!)]
              (run out spec :plate6 backend)
              (run out (assoc spec 3 3) :plate3 backend)))

          (#{:hierarchy :shell} id)
          (when-not mode
            (run out spec :centered raster/prepare-scalars)
            (when (= :hierarchy id) (run out spec :noncentered raster/prepare-scalars)))

          :else
          (run out spec (if mode :plate :centered) (if (= id :robust) compile! regression-backend)))))))
