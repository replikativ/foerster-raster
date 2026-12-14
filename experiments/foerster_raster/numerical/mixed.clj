(ns foerster-raster.numerical.mixed
  "Small mixed posterior checks with exact marginalization of the continuous sites."
  (:require [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.inference.numerical :as num]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.spindel.core :refer [task]]))

(def sensor
  (a/model [forecast ys hierarchy?]
           (let [mu (if hierarchy? (sample (d/normal 0.0 1.0) :id :mu) 0.0)
                 b (sample (d/normal mu 1.0) :id :bias)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (+ b (nth forecast i)) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             b)))

(def ys [0.6 -0.5 0.2 0.8])

(defn- adoption [z]
  ;; Deterministic heterogeneous agents with adoption thresholds and peer feedback.
  (loop [t 0 share 0.0 out []]
    (if (= t 4)
      out
      (let [threshold (+ (if z 0.25 0.12) (* 0.09 t) (* 0.3 share))
            n (loop [i 0 total 0]
                (if (= i 16384) total
                    (recur (inc i) (if (< (mod (* i 7919) 16384) (* threshold 16384.0))
                                     (inc total) total))))
            y (/ n 16384.0)]
        (recur (inc t) y (conj out y))))))

(defn- forecast [kind z]
  (if (#{:agents :two-sensors} kind)
    (adoption z)
    (if z [0.3 -0.1 0.4 0.1] [-0.4 0.1 0.2 0.0])))

(defn- exact [kind]
  ;; Integrate a shared Gaussian bias of variance v from each sensor.
  (let [v (if (= kind :hierarchy) 2.0 1.0)
        sensors (if (= kind :two-sensors) 2 1)
        stats (fn [z]
                (let [r (map - ys (forecast kind z))
                      s (reduce + r)
                      mean (/ s (+ (count r) (/ 1.0 v)))
                      ll (* -0.5 (- (reduce + (map * r r)) (* s mean)))]
                  [(+ (Math/log (if z 0.4 0.6)) (* sensors ll)
                      (if (= kind :hierarchy) (d/logpdf (d/laplace (if z 1.0 -1.0) 1.0) 0.2) 0.0))
                   mean]))
        [a x] (stats false) [b y] (stats true)
        p (/ 1.0 (+ 1.0 (Math/exp (- a b))))]
    [p (+ (* (- 1.0 p) x) (* p y))]))

(defn- factory [kind calls b]
  (let [hierarchy? (= kind :hierarchy)]
    (fn []
      (task
       (let [z (sample (d/flip 0.4) :id :strategy)
             _ (when hierarchy? (observe (d/laplace (if z 1.0 -1.0) 1.0) 0.2 :id :audit))
             f (do (swap! calls inc) (forecast kind z))]
         (loop [j 0 biases []]
           (if (< j (if (= kind :two-sensors) 2 1))
             (let [bias (if b
                          (peek (sample (block/block-dist b f) :id [:sensor j]))
                          (let [mu (if hierarchy? (sample (d/normal 0.0 1.0) :id [:mu j]) 0.0)
                                x (sample (d/normal mu 1.0) :id [:bias j])]
                            (loop [i 0]
                              (when (< i (count ys))
                                (observe (d/normal (+ x (nth f i)) 1.0) (nth ys i) :id [:y j i])
                                (recur (inc i))))
                            x))]
               (recur (inc j) (conj biases bias)))
             [(if z 1.0 0.0) (/ (reduce + biases) (count biases))])))))))

(defn- allocated []
  (.getTotalThreadAllocatedBytes (java.lang.management.ManagementFactory/getThreadMXBean)))

(defn- trial [kind b method seed n]
  (let [calls (atom 0)
        gradients (atom 0)
        blk (when (not= :rmh method)
              (update-in b [:capabilities :value+grad]
                         (fn [vg] (fn [x f] (swap! gradients inc) (vg x f)))))
        model (factory kind calls blk)
        burn (quot n 4)
        opts (merge {:chains 4 :seed seed}
                    (case method
                      :five {:method :kernel
                             :kernel (k/cycle n [(k/nuts-kernel 5 {:burn (* 5 burn)})
                                                 (k/single-site-mh-kernel 1 {:only #{:strategy}})]
                                              {:samples :all :burn burn})}
                      :nuts {:method :nuts :iterations n :burn burn}
                      (:rmh :block-rmh) {:method :rmh :iterations n :burn burn
                                         :step-size 0.9 :execution :trace}))
        before (allocated)
        start (System/nanoTime)
        posterior (harness/run-infer seed #(infer/infer model opts))
        seconds (/ (- (System/nanoTime) start) 1e9)
        mb (/ (- (allocated) before) 1e6)
        summaries (mapv #(diag/summary posterior %) [first second])
        truth (exact kind)
        means (mapv :mean summaries)]
    (prn kind method seed {:seconds seconds :mb mb :calls @calls :gradients @gradients :means means :truth truth
                           :rhat (mapv :rhat summaries)
                           :ess-s (mapv #(/ (:ess-bulk %) seconds) summaries)})
    (flush)
    (assert (= (repeat 4 (- n (quot n 4))) (:chain-lengths posterior)))
    (when blk
      (assert (if (= :block-rmh method) (zero? @gradients) (pos? @gradients)))
      (assert (<= @calls (* 4 (inc n)))))
    (when (>= n 1000)
      (assert (every? #(< (abs %) 0.15) (map - means truth))))))

(defn -main [& [iterations reps]]
  (try
    (let [compiles (atom 0)
          backend (cpu/reusable-backend #(do (swap! compiles inc) (cpu/backend %)))
          build #(num/conditional-block backend :sensor sensor ys %)
          b (build false)
          h (build true)]
      (let [initial @compiles]
        (prn :compiled initial)
        (doseq [kind [:switch :hierarchy :agents :two-sensors]
                :let [arms (cond-> [:rmh :block-rmh :nuts] (= kind :agents) (conj :five))]
                rep (range (parse-long (or reps "4")))
                method (if (even? rep) arms (reverse arms))]
          (trial kind (if (= kind :hierarchy) h b) method (+ 42 rep) (parse-long (or iterations "1200"))))
        (assert (= initial @compiles))
        (prn :final-compiles @compiles)))
    (finally (shutdown-agents))))
