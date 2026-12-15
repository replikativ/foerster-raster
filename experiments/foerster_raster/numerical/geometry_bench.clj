(ns foerster-raster.numerical.geometry-bench
  (:require [clojure.string :as str]
            [foerster-raster.numerical.group-bench :as group]
            [foerster-raster.numerical.ordered :as raster]
            [foerster-raster.numerical.suffix-bench :as suffix]
            [foerster-raster.numerical.warmup-bench :as b]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.ordered.joint :as joint]
            [org.replikativ.foerster.ordered.regions :as regions]))

;; Explicit auxiliary models exploit the affine response of this simulator.
;; Their scores supply forces only. The original task owns acceptance.
(def hierarchy
  (a/model []
           (let [m (sample (d/normal 0 1) :id :m)
                 a (sample (d/normal m 0.35) :id :a)
                 b (sample (d/normal m 0.35) :id :b)
                 c (sample (d/normal m 0.35) :id :c)
                 e (sample (d/normal m 0.35) :id :e)]
             (observe (d/normal (* 0.25 (+ (+ a b) (+ c e))) 0.7) 1.0 :id :reading)
             [m a b c e])))

(def shell
  (a/model []
           (let [law (d/normal 0 1)
                 a (sample law :id :a)
                 b (sample law :id :b)
                 c (sample law :id :c)
                 e (sample law :id :e)
                 f (sample law :id :f)
                 g (sample law :id :g)
                 h (sample law :id :h)
                 i (sample law :id :i)
                 r (+ (+ (+ (* a a) (* b b)) (+ (* c c) (* e e)))
                      (+ (+ (* f f) (* g g)) (+ (* h h) (* i i))))]
             (observe (d/normal r 2.0) 8.0 :id :reading)
             [a b c e f g h i])))

(defn segments [app]
  (let [parts (regions/bind app)
        scores (keep :segments parts)]
    (when-not (= 1 (count scores))
      (throw (ex-info "Expected one local score" {:parts (mapv #(select-keys % [:kind :reason]) parts)})))
    (first scores)))

(defn verify-gradient! [{:keys [addresses value+grad]}]
  (let [q (mapv #(+ -0.35 (* 0.12 %)) (range (count addresses)))
        score #(first (value+grad (double-array %)))
        g (second (value+grad (double-array q)))]
    (doseq [i (range (count q))]
      (let [fd (/ (- (score (update q i + 1e-5)) (score (update q i - 1e-5))) 2e-5)]
        (when-not (< (abs (- fd (nth g i))) 1e-6)
          (throw (ex-info "Gradient mismatch" {:i i :fd fd :g (nth g i)})))))))

(defn run [out snapshot? [id model reduced y sd eps steps]]
  (let [starts (atom 0) calls (atom 0)
        app (a/application model starts calls (suffix/simulate y 2048)
                           (* sd (Math/pow (- 1.0 (/ 0.3 2048)) 2048)))
        fixture {:app app :starts starts :calls calls}
        t (System/nanoTime)
        compact (a/application reduced)
        full (if snapshot? (raster/prepare-snapshot (segments compact))
                 (raster/prepare-series (segments compact)))
        local (if snapshot? (raster/prepare-snapshot (segments app))
                  ((:bind full) (segments app)))
        build (/ (- (System/nanoTime) t) 1e9)
        arms (mapv (fn [[arm binding target]]
                     (verify-gradient! binding)
                     [arm (assoc (joint/trajectory target binding eps steps) ::b/proposals 1)])
                   (cond-> [[:local local app] [:full full app]] snapshot? (conj [:reduced full compact])))
        sample (fn [method kernel burn n seed]
                 (if (= :reduced method)
                   (assoc (b/sample-chain compact burn n kernel seed) :calls 0)
                   (b/chain fixture burn n kernel seed)))]
    (println id :build build)
    (doseq [[arm kernel] arms] (sample arm kernel 100 300 56))
    (doseq [i (range 4) j (range (count arms))]
      (let [[method kernel] (arms (mod (+ i j) (count arms)))
            seed (+ 1401 i)
            {:keys [seconds calls draws]} (sample method kernel 300 2000 seed)]
        (.write out (str (str/join "\t" [(name id) (name method) seed build seconds calls
                                         (str/join "," (mapcat identity draws))]) "\n"))
        (.flush out)))))

(defn -main [& [mode]]
  (with-open [out (clojure.java.io/writer (str "target/geometry/" (or mode "foerster") ".tsv"))]
    (.write out "model\tmethod\tseed\tbuild\tseconds\tcalls\tdraws\n")
    (doseq [spec [[:hierarchy group/hierarchy hierarchy 1.0 0.7 0.18 9]
                  [:shell group/shell shell 8.0 2.0 0.17 8]]]
      (run out (= mode "snapshot") spec)))
  (shutdown-agents))
