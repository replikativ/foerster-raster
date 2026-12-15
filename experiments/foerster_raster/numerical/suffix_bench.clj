(ns foerster-raster.numerical.suffix-bench
  "Warm replay costs for a mixed task. See suffix.md for the analytical target."
  (:require [clojure.string :as str]
            [foerster-raster.numerical.ordered :as raster]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.force :as force]
            [org.replikativ.spindel.core :as sp]))

(defn simulate ^double [^double x ^long n]
  ;; Damped, periodically forced state. Its derivative w.r.t. x is a^n.
  (let [dt (/ 1.0 (double (max 1 n)))
        a (- 1.0 (* 0.3 dt))]
    (loop [i 0 s x]
      (if (< i n)
        (recur (inc i) (+ (* a s) (* dt (Math/sin (* 8.0 i dt)))))
        s))))

(def mixed
  (a/model [starts calls n y sigma]
           (let [near (deterministic (sp/await (sp/task (swap! starts inc) 0.0)) :id :near-data)
                 x (sample (d/normal 0 1) :id :x)]
             (observe (d/normal x 1) near :id :near)
             (let [forecast (sp/await (sp/task (swap! calls inc) (simulate x n)))]
               (observe (d/normal forecast sigma) y :id :remote)
               x))))

(def cases [[0.125 0.5] [2.0 0.5] [18.0 0.5] [2.0 2.0]])
(def costs [0 1024 32768 131072])
(def samplers [:mh :partial :short])

(defn- fixture [backend n [precision center]]
  (let [starts (atom 0)
        calls (atom 0)
        slope (Math/pow (- 1.0 (/ 0.3 (max 1 n))) n)
        y (simulate center n)
        sigma (/ slope (Math/sqrt precision))
        app (a/application mixed starts calls n y sigma)]
    (doseq [x [-3.0 0.0 1.0 3.0]]
      (when (> (abs (- (/ (- (simulate x n) y) sigma)
                       (* (- x center) (Math/sqrt precision)))) 1.0e-8)
        (throw (ex-info "Simulator calibration" {:n n :x x}))))
    {:app app :starts starts :calls calls :n n :precision precision :center center
     :bind (force/prepare app :x backend)}))

(defn- chain [{:keys [starts calls app bind precision n center]} method seed burn draws]
  (reset! starts 0)
  (reset! calls 0)
  (let [iterations (+ burn draws)
        opts {:samples :all :burn burn}
        step (case method :mh (/ 2.4 (Math/sqrt (+ precision 2.0))) :partial 0.18 :short 0.05)
        kernel (if (= method :mh)
                 (k/random-walk-mh-kernel iterations (assoc opts :step-size step))
                 (force/kernel iterations :x bind (assoc opts :step-size step :steps 6)))
        start (System/nanoTime)
        root (sp/world)
        xs (try
             (sp/with-world root
               (let [result (sp/value (infer/kernel-infer app kernel 1 {:seed seed}) 180000 ::timeout)]
                 (when (= ::timeout result) (throw (ex-info "Timeout" {})))
                 (mapv (comp m/get-value first) (m/get-particles result))))
             (finally
               (sp/release-world! root)
               (when-not (sp/await-complete root 15000 false)
                 (throw (ex-info "World cleanup timeout" {})))))
        seconds (/ (- (System/nanoTime) start) 1.0e9)]
    (when-not (and (= 1 @starts) (= (inc iterations) @calls) (= draws (count xs)))
      (throw (ex-info "Replay count" {:starts @starts :calls @calls :draws (count xs)})))
    [n precision center (name method) step seed burn @starts @calls seconds (str/join "," xs)]))

(defn run [path draws burn chains]
  ;; Reuse generated code only. Each fixture creates its own bound force.
  (let [binder (atom nil)
        backend (fn [segments]
                  (if-let [bind @binder]
                    (assoc (bind segments) :bind bind)
                    (let [compiled (raster/prepare-series segments)]
                      (reset! binder (:bind compiled))
                      compiled)))
        fixtures (vec (for [cost costs c cases] (fixture backend cost c)))]
    (doseq [method [:partial :mh :short :mh :partial]]
      (chain (first fixtures) method 41 100 400))
    (println :warmed)
    (with-open [out (clojure.java.io/writer path)]
      (.write out "n\tprecision\tcenter\tmethod\tstep\tseed\tburn\tstarts\tcalls\tseconds\tdraws\n")
      (doseq [i (range chains)
              [j f] (map-indexed vector (if (even? i) fixtures (reverse fixtures)))
              offset (range (count samplers))]
        (let [method (samplers (mod (+ i j offset) (count samplers)))
              row (chain f method (+ 704 i) burn draws)]
          (.write out (str (str/join "\t" row) "\n"))
          (.flush out)
          (println (vec (butlast row))))))))

(defn -main [& _]
  (run "target/suffix.tsv" 1500 250 4)
  (shutdown-agents))
