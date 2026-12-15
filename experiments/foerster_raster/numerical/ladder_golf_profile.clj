(require '[foerster-raster.numerical.ladder-hmc]
         '[foerster-raster.numerical.ordered :as adapter]
         '[org.replikativ.foerster.analysis :as a]
         '[org.replikativ.foerster.ordered.dense :as dense])
(let [fixture (first (filter #(and (= "golf" (:name %)) (= "large" (:level %)))
                             (comparison.ladder-inputs/read-cases "target/ordered-inputs.json")))
      app (apply a/application comparison.ladder/golf (:args fixture))
      p (dense/prepare app adapter/prepare-series {})
      run #(dense/chain p [0.0 0.0] {:eps 0.004 :steps 19 :seed 51 :draws % :burn 0})]
  (run 150)
  (with-open [rec (jdk.jfr.Recording. (jdk.jfr.Configuration/getConfiguration "profile"))]
    (.start rec)
    (println (:accepted (run 300)))
    (.stop rec)
    (.dump rec (.toPath (clojure.java.io/file "target/hmc/golf.jfr")))))
(shutdown-agents)
