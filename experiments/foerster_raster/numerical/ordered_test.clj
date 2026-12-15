(ns foerster-raster.numerical.ordered-test
  (:require [clojure.test :refer [deftest is]]
            [foerster-raster.numerical.kernel :as kernel]
            [foerster-raster.numerical.ordered :as raster]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.spindel.core :as sp :refer [task]]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.score :as score]))

(def hierarchical
  (a/model [ys scales]
           (let [mu (sample (d/normal 0 10) :id :mu)
                 x (sample (d/normal mu 1) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x (nth scales i)) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [mu x])))

(defn- close? [a b]
  (< (abs (- a b)) (* 1.0e-8 (max 1.0 (abs a) (abs b)))))

(defn- gradient [mu ys scales]
  ;; Independent Gaussian identity from the inverse of diag(s^2) + 11'.
  (let [w (map #(/ 1.0 (* % %)) scales)]
    (+ (/ (- mu) 100.0)
       (/ (reduce + 0.0 (map #(* %1 (- %2 mu)) w ys)) (reduce + 1.0 w)))))

(defn- value+grad [plan xs]
  (let [[v g] ((:value+grad plan) (double-array xs))]
    [v (vec g)]))

(deftest compiled-marginal-gradient
  (let [program (anf/prepare hierarchical)
        marginal (score/lower program :x)
        full (score/lower program)
        first-data [[0.75] [2.0]]
        compilations (atom 0)
        build kernel/build-kernel]
    (with-redefs [kernel/build-kernel (fn [form] (swap! compilations inc) (build form))]
      (let [compiled (raster/prepare (numeric/specialize marginal first-data))
            bind (:bind compiled)
            original (value+grad compiled [0.3])]
        (doseq [[ys scales :as args] [first-data [[] []] [[1.5] [0.3]]
                                      [[-0.2 1.0 3.0] [0.5 0.7 2.0]]
                                      [(vec (take 1500 (cycle [0.3 0.2 -0.1]))) (vec (repeat 1500 1.7))]]]
          (let [bound (bind (numeric/specialize marginal args))]
            (is (= [:mu] (:addresses bound)))
            (doseq [mu [-1.0 0.1 2.4]]
              (let [[v [g]] (value+grad bound [mu])
                    reference #(score/joint marginal args {:mu %})
                    h 1.0e-4
                    fd (/ (- (reference (+ mu h)) (reference (- mu h))) (* 2 h))
                    post (:posterior (score/evaluate marginal args {:mu mu}))]
                (is (close? v (reference mu)))
                (is (close? g (gradient mu ys scales)))
                (is (< (abs (- g fd)) 1.0e-6))
                (is (close? (+ v (d/logpdf post 0.2)) (score/joint full args {:mu mu :x 0.2})))))))
        (is (= original (value+grad compiled [0.3])))
        (is (thrown? clojure.lang.ExceptionInfo (value+grad compiled [0.1 0.2])))
        (is (thrown? clojure.lang.ExceptionInfo (bind (numeric/specialize full first-data))))
        (is (= 1 @compilations))))))

(deftest compiled-full-joint
  (let [program (score/lower (anf/prepare hierarchical))
        data [[1.0 -0.3] [0.5 2.0]]
        compiled (raster/prepare (numeric/specialize program data))]
    (is (= [:mu :x] (:addresses compiled)))
    (doseq [[mu x :as coords] [[0.0 0.0] [-1.0 2.0] [0.3 0.55]]]
      (let [[v [gm gx]] (value+grad compiled coords)]
        (is (close? v (score/joint program data {:mu mu :x x})))
        (is (close? gm (- x mu (/ mu 100.0))))
        (is (close? gx (+ (- mu x) (* 4.0 (- 1.0 x)) (* 0.25 (- -0.3 x)))))))))

(def affine
  (a/model [weights ys]
           (let [a (sample (d/normal 0 3) :id :intercept)
                 b (sample (d/normal 0 1) :id :slope)
                 x (sample (d/normal (+ a (* b 0.5)) 1.5) :id :local)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x 0.7) (nth ys i) :id [:shared i])
                 (observe (d/normal (+ a (* b (nth weights i))) 1) (nth ys i) :id [:linear i])
                 (recur (inc i))))
             [a b x])))

(deftest rebind-two-coordinate-kernel-across-models
  (let [full (score/lower (anf/prepare hierarchical))
        marginal (score/lower (anf/prepare affine) :local)
        args [[0.0 -1.2 3.4] [0.2 -0.5 1.5]]
        compiled (raster/prepare (numeric/specialize full [[] []]))
        bound ((:bind compiled) (numeric/specialize marginal args))
        reference (fn [v] (score/joint marginal args (zipmap [:intercept :slope] v)))]
    (is (= [:intercept :slope] (:addresses bound)))
    (doseq [v [[0.0 0.0] [0.5 -1.0] [-1.7 0.2]]]
      (let [[s g] (value+grad bound v)
            h 1.0e-5]
        (is (close? s (reference v)))
        (doseq [j [0 1]]
          (let [fd (/ (- (reference (update v j + h))
                         (reference (update v j - h))) (* 2 h))]
            (is (< (abs (- (nth g j) fd)) 1.0e-6))))))))

(deftest async-hmc-snapshot
  (let [program (score/lower (anf/prepare hierarchical) :x)
        region #(numeric/specialize program [[%] [1.0]])
        compiled (raster/prepare (region 0.0))
        root (sp/world)]
    (try
      (sp/with-world root
        (let [input (sp/signal root -4.0)
              prefixes (atom 0)
              snapshot (sp/spin (region (sp/await input)))
              model-for (fn [data] #(task
                                     (let [bound (sp/await (sp/task (swap! prefixes inc) ((:bind compiled) data)))
                                           target (raster/block-dist bound)
                                           x (sample target :id :mu :init [0.0])]
                                       (sp/await (sp/task (first x))))))
              kernel (k/hmc-kernel 250 {:step-size 0.25 :steps 8 :samples :all :burn 30})]
          (doseq [y [-4.0 4.0]]
            (reset! input y)
            (let [before @prefixes
                  result (sp/value (infer/kernel-infer (model-for (sp/value snapshot)) kernel 1 {:seed 77}) 60000 ::timeout)]
              (is (= 1 (- @prefixes before)))
              (is (not= ::timeout result))
              (when-not (= ::timeout result)
                (let [xs (mapv (comp m/get-value first) (m/get-particles result))]
                  (is (> (count xs) 150))
                  (is (< (abs (- (/ (reduce + xs) (count xs)) (/ y 1.02))) 0.45))))))))
      (finally
        (sp/release-world! root)
        (is (sp/await-complete root 10000 false))))))

(def robust
  (a/model [xs ys labels]
           (let [a (sample (d/normal 0 2) :id :a)
                 b (sample (d/normal 0 2) :id :b)
                 scale (+ 0.4 (* b b))]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/cauchy (+ a (* b (nth xs i))) scale) (nth ys i) :id [:y i])
                 (recur (inc i))))
             (loop [i 0]
               (when (< i (count labels))
                 (observe (d/bernoulli-logit (+ b (* a b))) (nth labels i) :id [:class i])
                 (recur (inc i))))
             [a b])))

(deftest nonlinear-scores
  (let [program (score/lower (anf/prepare robust))
        data [[0.0 -1.2 3.4] [0.2 -0.5 1.5] [1 1 0 0]]
        segments (residual/specialize program data)
        compiled (raster/prepare-series segments)]
    (is (= [1 1 3 4] (mapv :size segments)))
    (doseq [args [data [[] [] []] [[0.0] [5.0] [1 0]]]
            :let [bound ((:bind compiled) (residual/specialize program args))
                  reference #(score/joint program args (zipmap [:a :b] %))]
            v [[0.3 -0.6] [-0.1 1.0] [0.1 0.1]]]
      (let [[s g] (value+grad bound v)
            h 1.0e-5]
        (is (close? s (reference v)))
        (doseq [j [0 1]]
          (let [fd (/ (- (reference (update v j + h))
                         (reference (update v j - h))) (* 2 h))]
            (is (< (abs (- (nth g j) fd)) 1.0e-6))))))))
