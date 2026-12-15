(ns foerster-raster.numerical.warmup-bench
  (:require [clojure.string :as str]
            [foerster-raster.numerical.ordered :as raster]
            [foerster-raster.numerical.suffix-bench :as suffix]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.force :as force]
            [org.replikativ.foerster.ordered.warmup :as warm]
            [org.replikativ.foerster.proposal :as proposal]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :as sp]))

(def scenarios
  ;; name, quadratic x coefficient, linear x coefficient, z coefficient, reading, noise
  [[:weak 0.0 1.0 1.0 0.5 3.0]
   [:ridge 0.0 1.0 1.0 0.5 0.35]
   [:shift 0.0 1.0 0.2 2.0 0.7]
   [:curved 0.8 0.0 1.0 0.5 0.45]
   [:wells 1.0 0.0 0.15 1.0 0.35]])

(def steps 2048)

(defn forecast [x z a b c]
  (suffix/simulate (+ (* a x x) (* b x) (* c z)) steps))

(def model
  (a/model [starts calls a b c y sd]
           (let [u (deterministic (sp/await (sp/task (swap! starts inc) 0.0)) :id :u)
                 x (sample (d/normal 0 1) :id :x)]
             (observe (d/normal x 1) u :id :near-x)
             (let [v (deterministic (sp/await (sp/task 0.0)) :id :v)
                   z (sample (d/normal 0 1) :id :z)]
               (observe (d/normal z 1) v :id :near-z)
               (let [f (sp/await (sp/task (swap! calls inc) (forecast x z a b c)))]
                 (observe (d/normal f sd) y :id :remote)
                 [x z])))))

(defn walk [address scale]
  (let [draw (proposal/random-walk scale)]
    (k/kernel 1 (fn [t context]
                  (trace/mh-step t (assoc context :propose draw
                                          :select (fn [_ _] {:targets #{address}
                                                             :log-selection (constantly 0.0)})))))))

(defn fixture [backend [id a b c y sd]]
  (let [starts (atom 0) calls (atom 0)
        slope (Math/pow (- 1.0 (/ 0.3 steps)) steps)
        app (a/application model starts calls a b c (suffix/simulate y steps) (* slope sd))
        addresses [:x :z]
        binds (into {} (map (fn [addr] [addr (force/prepare app addr backend)]) addresses))
        moves (fn [f] (k/cycle 1 (mapv f addresses) {:samples :all}))
        hmc (fn [n] (moves #(force/kernel 1 % (binds %) {:step-size 0.18 :steps n})))]
    {:app app :starts starts :calls calls :id id
     :candidates [[:long (hmc 6)] [:mh (moves #(walk % 1.4))]
                  [:short (hmc 3)] [:small (moves #(walk % 0.55))]]}))

(defn sample-chain [app burn draws kernel seed]
  (let [k (assoc kernel :burn burn :num-iterations (+ burn draws))
        start (System/nanoTime)
        root (sp/world)
        xs (try
             (sp/with-world root
               (let [result (sp/value (infer/kernel-infer app k 1 {:seed seed}) 180000 ::timeout)]
                 (when (= result ::timeout) (throw (ex-info "Timeout" {})))
                 (mapv (comp m/get-value first) (m/get-particles result))))
             (finally
               (sp/release-world! root)
               (when-not (sp/await-complete root 15000 false)
                 (throw (ex-info "World cleanup" {})))))
        seconds (/ (- (System/nanoTime) start) 1.0e9)]
    (when-not (= draws (count xs))
      (throw (ex-info "Draw count" {:draws (count xs)})))
    {:draws xs :seconds seconds}))

(defn chain [{:keys [starts calls app]} burn draws kernel seed]
  (reset! starts 0)
  (reset! calls 0)
  (let [{:keys [draws] :as result} (sample-chain app burn draws kernel seed)]
    (when-not (and (= 1 @starts) (= (inc (* (or (::proposals kernel) 2) (+ burn (count draws)))) @calls))
      (throw (ex-info "Replay counts" {:starts @starts :calls @calls :draws (count draws)})))
    (assoc result :calls @calls)))

(defn fixtures []
  (let [binder (atom nil)
        backend (fn [segments]
                  (if-let [bind @binder]
                    (assoc (bind segments) :bind bind)
                    (let [compiled (raster/prepare-series segments)]
                      (reset! binder (:bind compiled))
                      compiled)))]
    (mapv #(fixture backend %) scenarios)))

(defn run [path]
  (let [fixtures (fixtures)
        first-case (first fixtures)]
    (doseq [i (range 2) [_ kernel] (:candidates first-case)]
      (chain first-case 100 350 kernel (+ 10 i)))
    (with-open [out (clojure.java.io/writer path)]
      (.write out "model\tmethod\tselected\tpilot_score\tpilot_seconds\tseed\tseconds\tcalls\tx\tz\n")
      (doseq [{:keys [id candidates] :as fixture} fixtures]
        (let [choice (warm/select-kernel candidates [31 32 33 34] 16 (partial chain fixture 96 320))
              reports (into {} (map (juxt :id identity) (:reports choice)))]
          (println id :selected (:id choice) (mapv (juxt :id :score) (:reports choice)))
          (doseq [i (range 4) j (range 4)]
            (let [[method candidate] (candidates (mod (+ i j) 4))
                  selected (= method (:id choice))
                  seed (+ 801 i)
                  {:keys [seconds calls draws]} (chain fixture 200 1000
                                                       (if selected (:kernel choice) candidate) seed)
                  row [(name id) (name method) selected (:score (reports method))
                       (:seconds (reports method)) seed seconds calls
                       (str/join "," (map first draws)) (str/join "," (map second draws))]]
              (.write out (str (str/join "\t" row) "\n"))
              (.flush out))))))))

(defn followup [path]
  ;; Replay the two flagged decisions in the recorded experiment. Do not
  ;; retune, pool draws with the first run, or use this to rank candidates.
  (with-open [out (clojure.java.io/writer path)]
    (.write out "model\tmethod\tseed\tseconds\tcalls\tx\tz\n")
    (doseq [spec scenarios :when (#{:ridge :curved} (first spec))
            :let [f (fixture raster/prepare-series spec)
                  method :small
                  kernel (get (into {} (:candidates f)) method)]
            seed (range 901 905)]
      (let [{:keys [seconds calls draws]} (chain f 500 4000 kernel seed)]
        (.write out (str (str/join "\t" [(name (:id f)) (name method) seed seconds calls
                                         (str/join "," (map first draws))
                                         (str/join "," (map second draws))]) "\n"))
        (.flush out)))))

(defn -main [& [mode]]
  (case mode
    nil (run "target/warmup.tsv")
    "followup" (followup "target/warmup-followup.tsv"))
  (shutdown-agents))
