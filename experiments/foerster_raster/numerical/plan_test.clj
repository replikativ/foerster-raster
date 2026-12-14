(ns foerster-raster.numerical.plan-test
  (:require [clojure.test :refer [deftest is]]
            [foerster-raster.numerical.cpu :as cpu]
            [org.replikativ.foerster.inference.numerical.plan :as plan]
            [org.replikativ.foerster.inference.numerical :as num]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe factor]]))

(defn- evaluate [p x fixed]
  (let [[score grad] ((block/capability (:block p) :value+grad) (double-array x) fixed)]
    [score (vec grad)]))

(def regression
  (a/model [ys]
           (let [x (sample (d/normal 0.0 1.0) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (+ x x) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             x)))

(deftest rebind-data
  (let [p (cpu/prepare (a/application regression [1.0 2.0]))
        q ((:bind p) (a/application regression [2.0 3.0 4.0]))]
    (is (= :complete (:status q)))
    (is (= [11.5] (second (evaluate q [0.5] nil))))
    (is (= [1.5] (second (evaluate p [0.5] nil))))
    (is (= :new-layout (-> ((:bind p) (a/application regression [1.0 1.0]))
                           :refusals first :reason)))
    (is (thrown? clojure.lang.ExceptionInfo (evaluate p [] nil)))))

(def mixed
  (a/model []
           (let [a (sample (d/normal 0.0 1.0) :id :a)
                 b (sample (d/normal a 2.0) :id :b)]
             (observe (d/laplace a 1.0) 0.0 :id :unsupported)
             (observe (d/normal b 1.0) 2.0 :id :ok)
             b)))

(deftest conditional-gradient
  (let [p (cpu/prepare (a/application mixed))
        fixed (double-array [3.0 9.0])]
    (is (= :partial (:status p)))
    (is (= [:b] (:active-addresses p)))
    (is (= [1.5] (second (evaluate p [1.0] fixed))))
    (is (= [3.0 9.0] (vec fixed)))
    (is (thrown? clojure.lang.ExceptionInfo (evaluate p [1.0] nil)))))

(deftest validate-before-ad
  (let [m (a/model []
                   (let [s (sample (d/normal 0.0 1.0) :id :s)]
                     (observe (d/normal 0.0 s) 1.0 :id :y)
                     s))
        p (cpu/prepare (a/application m))]
    (is (= ::d/invalid-parameters
           (try (evaluate p [-1.0] nil)
                (catch clojure.lang.ExceptionInfo e (:type (ex-data e))))))))

(deftest factor-derivative
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (factor (* x x))
                     x))]
    (is (= [2.0] (second (evaluate (cpu/prepare (a/application m)) [2.0] nil))))))

(deftest refuse-without-running
  (let [calls (atom 0)
        opaque #(swap! calls inc)
        m (a/model [f]
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (observe (d/normal (f x) 1.0) 0.0 :id :y)
                     x))]
    (is (= :declined (:status (cpu/prepare opaque))))
    (is (= :declined (:status (cpu/prepare (a/application m (fn [_] (opaque)))))))
    (is (zero? @calls))))

(deftest logit-tails
  (let [m (a/model [k]
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (observe (d/binomial-logit 3 x) k :id :y)
                     (observe (d/bernoulli-logit x) 1 :id :z)
                     x))
        p (cpu/prepare (a/application m 2))]
    (is (= [-1001.0] (second (evaluate p [1000.0] nil))))
    (is (= [1003.0] (second (evaluate p [-1000.0] nil))))
    (is (= :declined (:status (plan/inspect (a/application m 4)))))))

(deftest shared-rate
  (let [m (a/model [k y]
                   (let [x (sample (d/normal 0.0 1.0) :id :x)
                         rate (Math/exp x)]
                     (observe (d/poisson rate) k :id :k)
                     (observe (d/exponential rate) y :id :y)
                     x))
        p (cpu/prepare (a/application m 4 2.0))]
    (is (= [2.0] (second (evaluate p [0.0] nil))))
    (is (= :declined (:status (plan/inspect (a/application m 1.5 2.0)))))
    (is (= :declined (:status (plan/inspect (a/application m 4 -1.0)))))))

(deftest constrained-coordinate-composes-with-a-real-coordinate
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)
                         wait (sample (d/exponential (Math/exp x)) :id :wait)]
                     (observe (d/normal wait 1.0) 3.0 :id :y)
                     wait))
        p (cpu/prepare (a/application m))
        theta [0.0 (Math/log 2.0)]
        [v g] (evaluate p theta nil)]
    (is (= [:real :positive] (:supports p)))
    (is (= :fused (:score-mode p)))
    (is (= [0.0 2.0] (block/constrain (:block p) theta)))
    (is (= [-1.0 1.0] g))
    (is (= v (+ (d/logpdf (d/normal 0.0 1.0) 0.0)
                (d/logpdf (d/exponential 1.0) 2.0)
                (d/logpdf (d/normal 2.0 1.0) 3.0)
                (Math/log 2.0))))))

(deftest conditional-positive-coordinate
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)
                         wait (sample (d/exponential (Math/exp x)) :id :wait)]
                     (observe (d/laplace x 1.0) 0.0 :id :opaque)
                     wait))
        p (cpu/prepare (a/application m))
        fixed (double-array [(Math/log 2.0) 99.0])]
    (is (= [:wait] (:active-addresses p)))
    (is (= :reference (:score-mode p)))
    (is (= [-3.0] (second (evaluate p [(Math/log 2.0)] fixed))))
    (is (= 99.0 (aget fixed 1)))))

(deftest zero-inflation-uses-exact-base-mass
  (let [m (a/model [p]
                   (let [x (sample (d/normal 0.0 1.0) :id :x)
                         law (d/zero-inflated p (d/poisson (Math/exp x)))]
                     (observe law 0 :id :zero)
                     (observe law 2 :id :two)
                     x))
        p (cpu/prepare (a/application m 0.5))
        expected (- 1.0 (/ 1.0 (inc (Math/exp 1.0))))]
    (is (< (abs (- expected (first (second (evaluate p [0.0] nil))))) 1e-12))
    (doseq [weight [0.0 1.0]]
      (is (= :declined (:status (plan/inspect (a/application m weight))))))))

(deftest zero-inflation-requires-an-explicit-mass-rule
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (observe (d/zero-inflated 0.4 (d/normal x 1.0)) 0.0 :id :y)
                     x))]
    (is (= :declined (:status (plan/inspect (a/application m)))))))

(deftest fused-score-retains-library-semantics
  (let [p (cpu/prepare (a/application regression (mapv #(* 0.031 %) (range 259))))
        score (block/capability (:block p) :log-density)]
    (is (= :fused (:score-mode p)))
    (doseq [x [0.0 -0.0 0.314 -1.0e-160 1.0e152 1.0e160]]
      (is (= (Double/doubleToRawLongBits (score (double-array [x]) nil))
             (Double/doubleToRawLongBits (first (evaluate p [x] nil))))))
    ;; A finite input can overflow a mean expression. The normal
    ;; constructor must still report its usual validation error.
    (is (= ::d/invalid-parameters
           (try (evaluate p [Double/MAX_VALUE] nil)
                (catch clojure.lang.ExceptionInfo e (:type (ex-data e))))))
    (let [calls (atom 0)
          original d/logpdf]
      (with-redefs [d/logpdf (fn [law x] (swap! calls inc) (original law x))]
        (evaluate p [0.5] nil)
        (is (= 260 @calls))))))

(def interleaved
  (a/model []
           (let [x (sample (d/normal 0.0 1.0) :id :x)]
             (observe (d/normal x 1.0) 1.0 :id :first)
             (observe (d/normal (* x x) 1.0) 1.0 :id :middle)
             (observe (d/normal x 1.0) 2.0 :id :last)
             x)))

(def constant-observation
  (a/model []
           (let [x (sample (d/normal 0.0 1.0) :id :x)]
             (observe (d/normal 1.0 1.0) 2.0 :id :fixed)
             x)))

(deftest grouping-must-not-change-the-joint
  (doseq [model [constant-observation mixed]]
    (is (= :reference (:score-mode (plan/inspect (a/application model)))))))

(deftest interleaved-runs-preserve-order-and-reuse-kernels
  (let [p (cpu/prepare (a/application interleaved))
        score (block/capability (:block p) :log-density)]
    (is (= :fused (:score-mode p)))
    (is (= 3 (:kernel-count p)))
    (doseq [x [-3.25 -0.1 0.0 0.31 1.0 2.25 10000.0]]
      (let [[joint [gradient]] (evaluate p [x] nil)]
        (is (= (score (double-array [x]) nil) joint))
        (is (< (Math/abs (- gradient (- 3.0 x (* 2.0 x x x)))) 1e-8))))))

(deftest exact-rules-compose-with-validation
  (let [model (a/model []
                       (let [x (sample (d/normal 0.0 1.0) :id :x)]
                         (observe (d/exponential (Math/exp x)) 2.0 :id :wait)
                         x))
        p (cpu/prepare (a/application model))
        score (block/capability (:block p) :log-density)]
    (is (= :fused (:score-mode p)))
    (is (= [(score (double-array [0.0]) nil) [-1.0]] (evaluate p [0.0] nil)))
    (doseq [x [-1000.0 1000.0]]
      (is (= ::d/invalid-parameters
             (try (evaluate p [x] nil)
                  (catch clojure.lang.ExceptionInfo e (:type (ex-data e)))))))
    (let [calls (atom 0)
          original d/exponential]
      (with-redefs [d/exponential (fn [rate] (swap! calls inc) (original rate))]
        (evaluate p [0.0] nil)
        (is (= 1 @calls))))))

(deftest reusable-backend-rebinds-and-replaces
  (let [calls (atom [])
        provider (cpu/reusable-backend
                  (fn [[shape value]]
                    (swap! calls conj shape)
                    {:runs [value]
                     :bind (fn [[s v]] (when (= s shape) [v]))}))]
    (is (= [[1] [2] [3] [4]] (mapv (comp :runs provider) [[:a 1] [:a 2] [:b 3] [:a 4]])))
    (is (= [:a :b :a] @calls))))

(def calibration
  (a/model [forecast ys]
           (let [bias (sample (d/normal (first forecast) 1.0) :id :bias)
                 sigma (sample (d/exponential 1.0) :id :sigma)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (+ bias (nth forecast i)) sigma) (nth ys i) :id [:y i])
                 (recur (inc i))))
             bias)))

(deftest conditional-inputs
  (let [compiled (atom 0)
        b (num/conditional-block #(do (swap! compiled inc) (cpu/backend %)) :cal calibration [1.0 -1.0])]
    (doseq [v [[0.0 0.0] [1.0 -2.0] [0.0 0.0]]]
      (let [law (block/block-dist b v)
            x [0.25 -0.3]
            [score grad] (block/value+grad law x)
            slope (fn [i] (let [f #(d/logpdf law (update x i + %))]
                            (/ (- (f 1e-5) (f -1e-5)) 2e-5)))]
        (is (= score (d/logpdf law x)))
        (is (every? #(< (abs %) 1e-6) (map - grad (map slope [0 1]))))
        (is (= 2 (count (d/draw law))))
        (is (= #{[:y 0] [:y 1]} (set (keys ((block/capability b :pointwise) (double-array x) v)))))))
    (is (= 1 @compiled))
    (doseq [bad [[1.0] [1.0 ##NaN] [1.0 "x"]]]
      (is (thrown? clojure.lang.ExceptionInfo (block/value+grad (block/block-dist b bad) [0.0 0.0]))))))
