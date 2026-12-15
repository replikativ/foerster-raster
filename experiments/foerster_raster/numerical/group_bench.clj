(ns foerster-raster.numerical.group-bench
  (:require [clojure.string :as str]
            [foerster-raster.numerical.suffix-bench :as suffix]
            [foerster-raster.numerical.warmup-bench :as b]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.joint :as joint]
            [org.replikativ.foerster.ordered.warmup :as warm]
            [org.replikativ.spindel.core :as sp]))

(def hierarchy
  (a/model [starts calls y sd]
           (deterministic (sp/await (sp/task (swap! starts inc))) :id :start)
           (let [m (sample (d/normal 0 1) :id :m)
                 a (sample (d/normal m 0.35) :id :a)
                 b (sample (d/normal m 0.35) :id :b)
                 c (sample (d/normal m 0.35) :id :c)
                 e (sample (d/normal m 0.35) :id :e)
                 f (sp/await (sp/task (swap! calls inc)
                                      (suffix/simulate (* 0.25 (+ a b c e)) 2048)))]
             (observe (d/normal f sd) y :id :reading)
             [m a b c e])))

(def shell
  (a/model [starts calls y sd]
           (deterministic (sp/await (sp/task (swap! starts inc))) :id :start)
           (let [law (d/normal 0 1)
                 a (sample law :id :a)
                 b (sample law :id :b)
                 c (sample law :id :c)
                 e (sample law :id :e)
                 f (sample law :id :f)
                 g (sample law :id :g)
                 h (sample law :id :h)
                 i (sample law :id :i)
                 v [a b c e f g h i]
                 s (sp/await (sp/task (swap! calls inc)
                                      (suffix/simulate (reduce + (map * v v)) 2048)))]
             (observe (d/normal s sd) y :id :reading)
             v)))

(defn run [out long? [id model y sd scale expected]]
  (let [starts (atom 0) calls (atom 0)
        app (a/application model starts calls (suffix/simulate y 2048)
                           (* sd (Math/pow (- 1.0 (/ 0.3 2048)) 2048)))
        groups (joint/groups app)
        _ (when-not (= [expected] groups) (throw (ex-info "Unexpected groups" {:groups groups})))
        group (first groups)
        fixture {:app app :starts starts :calls calls}
        scalar (assoc (k/cycle 1 (mapv #(b/walk % scale) group) {:samples :all})
                      ::b/proposals (count group))
        _ (b/chain fixture 40 100 scalar 50)
        pilots (mapv #(b/chain fixture 100 300 scalar %) [51 52 53 54])
        fit (reduce + (map :seconds pilots))
        cov (warm/walk-covariance (mapcat :draws pilots))
        diagonal (mapv (fn [i row] (assoc (vec (repeat (count group) 0.0)) i (row i))) (range) cov)
        move #(assoc (joint/kernel app group %) ::b/proposals 1)
        arms (if long? [[:joint (move cov)]] [[:scalar scalar] [:joint (move cov)] [:diag (move diagonal)]])]
    (println id group :fit fit)
    (doseq [[_ kernel] arms] (b/chain fixture 40 100 kernel 55))
    (doseq [i (range 4) j (range (count arms))]
      (let [[method kernel] (arms (mod (+ i j) (count arms)))
            seed (+ (if long? 1301 1201) i)
            {:keys [seconds calls draws]} (b/chain fixture (if long? 800 300) (if long? 8000 2000) kernel seed)]
        (.write out (str (str/join "\t" [(name id) (name method) seed fit seconds calls
                                         (str/join "," (mapcat identity draws))]) "\n"))
        (.flush out)))))

(defn -main [& [mode]]
  (let [long? (= mode "followup")]
    (with-open [out (clojure.java.io/writer (if long? "target/groups-followup.tsv" "target/groups.tsv"))]
      (.write out "model\tmethod\tseed\tfit\tseconds\tcalls\tdraws\n")
      (doseq [spec [[:hierarchy hierarchy 1.0 0.7 0.55 [:m :a :b :c :e]]
                    [:shell shell 8.0 2.0 1.4 [:a :b :c :e :f :g :h :i]]]]
        (run out long? spec))))
  (shutdown-agents))
