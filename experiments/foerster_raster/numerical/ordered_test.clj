(ns foerster-raster.numerical.ordered-test
  (:require [clojure.test :refer [deftest is]]
            [foerster-raster.numerical.kernel :as kernel]
            [foerster-raster.numerical.ordered :as raster]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.savepoint :as savepoint]
            [org.replikativ.spindel.core :as sp :refer [task]]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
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
        segments (residual/specialize program data)]
    (is (= [1 1 3 4] (mapv :size segments)))
    (doseq [compiled [(raster/prepare-series segments) (raster/prepare-scalar-series segments)]
            args [data [[] [] []] [[0.0] [5.0] [1 0]]]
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

(def suspended
  (a/model [calls ys]
           (sp/await (sp/task (swap! calls conj :start)))
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x 2) (nth ys i) :id [:y i])
                 (recur (inc i))))
             (sp/await (sp/task (swap! calls conj :middle)))
             (let [z (sample (d/normal 0 2) :id :z)]
               (observe (d/normal z 1) 0.75 :id :last)
               (sp/await (sp/task (swap! calls conj :end) [x z]))))))

(defn- await-op [op]
  (let [p (promise)]
    ((async/op-of op) #(deliver p [:ok %]) #(deliver p [:error %]))
    (let [[k v] (deref p 15000 [:timeout nil])]
      (case k :ok v :error (throw v) :timeout (throw (ex-info "Trace timed out" {}))))))

(deftest automatic-probes-agree-with-replay
  (let [calls (atom [])
        app (a/application suspended calls [1.0 2.0])
        builds (atom 0)
        build kernel/build-kernel
        probes (with-redefs [kernel/build-kernel (fn [form] (swap! builds inc) (build form))]
                 (raster/inspect app))
        [left right] (filter #(= :probe (:kind %)) probes)
        root (sp/world)
        session (savepoint/open! root {:seed [13 37]})]
    (try
      (is (= [:boundary :probe :boundary :probe :boundary] (mapv :kind probes)))
      (is (= [[:x] [:z]] (mapv :addresses [left right])))
      (is (= 2 @builds))
      (is (empty? @calls))
      (let [initial (await-op (trace/run session app (trace/policy {:init? true}) {:anchor? trace/anchor?}))
            move (trace/policy {:keep? true :constraints {:x 0.25}})
            replay (await-op (trace/reexecute initial #{:x} move {::trace/inline-observations? true}))]
        (is (= [:start :middle :end :middle :end] @calls))
        (is (= 0.25 (first (:trace/result replay))))
        (doseq [t [initial replay]]
          (is (nil? (:trace/error t)))
          (is (= [:x [:y 0] [:y 1] :z :last] (mapv :address (trace/entries t))))
          (let [[x z] (:trace/result t)
                [a [da]] (value+grad left [x])
                [b [db]] (value+grad right [z])]
            (is (close? (+ a b) (trace/log-joint t)))
            (is (close? da (- 0.75 (* 1.5 x))))
            (is (close? db (- 0.75 (* 1.25 z)))))))
      (finally
        (await-op (savepoint/close-op session))
        (sp/release-world! root)
        (is (sp/await-complete root 15000 false))))))

(deftest mixed-task-can-stop-at-observation
  (let [calls (atom [])
        app (a/application suspended calls [1.0 2.0])
        root (sp/world)
        session (savepoint/open! root {:seed [13 37]})]
    (try
      (let [partial (await-op (trace/run session app (trace/policy {:init? true})
                                         {:anchor? trace/anchor?
                                          :until #(= [:y 0] (:savepoint/address %))}))]
        (is (= [:y 0] (get-in partial [:trace/pending :savepoint/address])))
        (is (= [:start] @calls)))
      (finally
        (await-op (savepoint/close-op session))
        (sp/release-world! root)
        (is (sp/await-complete root 15000 false))))))

(def captured
  (a/model [counter reading]
           (let [y (deterministic (sp/await (sp/task (swap! counter inc) reading)) :id :reading)
                 x (sample (d/normal 0 1) :id :x)]
             (observe (d/normal x 1) y :id :near)
             (let [downstream (sp/await (sp/task x))]
               (observe (d/normal downstream 1) 2.0 :id :far)
               x))))

(deftest partial-hmc-corrects-for-an-async-likelihood
  (let [counter (atom 0)
        app (a/application captured counter -2.0)
        transition (raster/partial-hmc app :x 1100 {:step-size 0.16 :steps 6 :samples :all :burn 100})
        root (sp/world)]
    (try
      (sp/with-world root
        (let [measure (sp/value (infer/kernel-infer app transition 1 {:seed 23}) 120000 ::timeout)
              xs (mapv (comp m/get-value first) (m/get-particles measure))
              mean (/ (reduce + xs) (count xs))
              variance (- (/ (reduce + (map #(* % %) xs)) (count xs)) (* mean mean))]
          (is (= 1 @counter))
          (is (= 1000 (count xs)))
          ;; The partial target has mean -1 and variance 1/2.
          (is (< (abs mean) 0.15))
          (is (< (abs (- variance (/ 1.0 3))) 0.10))))
      (finally
        (sp/release-world! root)
        (is (sp/await-complete root 15000 false))))))

(deftest single-row-snapshot
  (let [column (double-array [2.0])
        row {:size 1 :addresses [:x :z] :columns [column]
             :body [:ordered-sum [:multiply [:column 0] [:theta 0]]]}
        second-row (assoc row :body [:ordered-sum [:square [:theta 1]]])
        compiled (raster/prepare-snapshot [row second-row])]
    (aset column 0 7.0)
    (is (nil? (:bind compiled)))
    (is (= [15.0 [2.0 6.0]] (value+grad compiled [3.0 3.0])))
    (doseq [bad [[] [row (assoc second-row :addresses [:z :x])]
                 [(assoc row :size 2 :columns [(double-array [1 2])])]
                 [(assoc row :columns [(double-array [##Inf])])]]]
      (is (thrown? clojure.lang.ExceptionInfo (raster/prepare-snapshot bad))))))

(deftest scalar-adjoints
  (let [row {:size 1 :addresses [:x :z] :columns [(double-array [2.0])]
             :body [:ordered-sum [:multiply [:column 0] [:theta 1]]]}
        other (assoc row :body [:ordered-sum [:square [:theta 0]]])
        snapshot (raster/prepare-scalars [row other])
        series (raster/prepare-scalar-series [row other])
        more (assoc row :size 3 :columns [(double-array [1.0 2.0 4.0])])]
    (doseq [plan [snapshot series]]
      (is (= [19.0 [6.0 2.0]] (value+grad plan [3.0 5.0])))
      (is (thrown? clojure.lang.ExceptionInfo (value+grad plan [1.0])))
      (is (thrown? clojure.lang.ExceptionInfo (value+grad plan [##NaN 1.0]))))
    (is (= [35.0 [0.0 7.0]] (value+grad ((:bind series) [more]) [3.0 5.0])))
    (is (thrown? clojure.lang.ExceptionInfo
                 (raster/prepare-scalars [(assoc row :addresses (vec (range 17)))])))))

(deftest sparse-adjoints-across-reduction-sizes
  (let [row (fn [n]
              {:size n :addresses [:u :v :w]
               :columns [(double-array (map #(- (mod % 17) 8.0) (range n)))]
               :body [:ordered-sum [:add [:multiply [:theta 2] [:column 0]] [:square [:theta 0]]]]})
        bind (:bind (raster/prepare-scalar-series [(row 1)]))]
    (doseq [n [1 17 513 65537]]
      (let [segment (row n)
            total (+ -8.0 (reduce + (first (:columns segment))))
            [s g] (value+grad (bind [(row 1) segment]) [2.0 3.0 4.0])]
        (is (== s (+ (* 4 total) (* 4 (inc n)))))
        (is (= g [(* 4.0 (inc n)) 0.0 total]))))))

(def driven-system
  (a/model [forcing measurements]
           (let [a (sample (d/normal 0 1) :id :a)
                 b (sample (d/normal 0 1) :id :b)]
             (loop [i 0 x 0.0 v 0.5]
               (if (< i (count forcing))
                 (let [position (+ (* a x) v)
                       velocity (+ (* b v) (nth forcing i))]
                   (observe (d/normal position 0.5) (nth measurements i) :id [:measurement i])
                   (recur (inc i) position velocity))
                 x)))))

(defn- series [n]
  [(mapv #(Math/sin (* 0.05 %)) (range n))
   (mapv #(Math/cos (* 0.02 %)) (range n))])

(defn- fold-score [model inputs]
  (residual/specialize-folds (score/lower (anf/prepare model)) inputs 100001))

(defn- driven-reference [[us ys] [a b]]
  ;; Forward sensitivities, independent of Raster and the IR evaluator.
  (loop [i 0 x 0.0 v 0.5 xa 0.0 xb 0.0 vb 0.0
         score (+ (d/logpdf (d/normal 0 1) a) (d/logpdf (d/normal 0 1) b))
         da (- a) db (- b)]
    (if (< i (count us))
      (let [p (+ (* a x) v)
            pa (+ x (* a xa))
            pb (+ (* a xb) vb)
            delta (* 4.0 (- (ys i) p))]
        (recur (inc i) p (+ (* b v) (us i)) pa pb (+ v (* b vb))
               (+ score (d/logpdf (d/normal p 0.5) (ys i)))
               (+ da (* delta pa)) (+ db (* delta pb))))
      [score [da db]])))

(deftest compiled-observation-scan
  (let [segments #(fold-score driven-system (series %))
        compiled (raster/prepare-series (segments 3))
        q [0.78 0.55]
        original (value+grad compiled q)]
    (is (= 2 (:kernel-count compiled)))
    (is (= 1 (:indexed-kernel-count compiled)))
    (doseq [n [0 1 32 4096]
            :let [regions (segments n)
                  bound ((:bind compiled) regions)
                  [expected grad] (driven-reference (series n) q)
                  [actual g] (value+grad bound q)]]
      (is (= [:a :b] (:addresses bound)))
      (is (close? expected actual))
      (is (every? true? (map close? g grad)))
      (is (close? actual (reduce + (map #(numeric/interpret % q) regions))))
      (when (pos? n) (is (= :ordered-scan (first (:body (last regions)))))))
    (is (= original (value+grad compiled q)))
    (is (thrown? clojure.lang.ExceptionInfo
                 ((:bind compiled) (assoc-in (segments 3) [2 :folds 0 :size] 4))))))

(def terminal-system
  (a/model [forcing]
           (let [theta (sample (d/normal 0 1) :id :theta)
                 y (loop [i 0 state 0.0]
                     (if (< i (count forcing))
                       (recur (inc i) (+ (* theta state) (nth forcing i)))
                       state))]
             (observe (d/normal y 0.5) 1.0 :id :y)
             theta)))

(deftest compiled-terminal-recurrence
  (let [plan (score/lower (anf/prepare terminal-system))
        segments #(residual/specialize-folds plan [%] 10001)
        compiled (raster/prepare-series (segments [1.0 2.0 3.0]))]
    (is (= -39.5 (first (second (value+grad compiled [0.5])))))
    (doseq [n [1 64 10000]
            :let [xs (first (series n))
                  bound ((:bind compiled) (segments xs))
                  eval-score (fn [x] (:joint (score/evaluate plan [xs] {:theta x})))
                  [v [g]] (value+grad bound [0.75])
                  fd (/ (- (eval-score 0.750001) (eval-score 0.749999)) 2.0e-6)]]
      (is (close? v (eval-score 0.75)))
      (is (< (abs (- g fd)) (* 1e-6 (max 1.0 (abs g))))))))

(deftest repeated-index-gradient-and-rebinding
  (let [addresses (vec (range 65))
        row (fn [i x]
              {:addresses addresses :size 1 :columns [(double-array [x])]
               :body [:ordered-sum [:multiply [:column 0] [:theta i]]]})
        rows (mapv row addresses (repeat 1.0))
        compiled (raster/prepare-series rows)
        bind (:bind compiled)
        q (mapv double addresses)
        run (fn [indices] (mapv row indices (repeat 1.0)))]
    (is (= 1 (:kernel-count compiled) (:indexed-kernel-count compiled)))
    (is (= [(reduce + q) (vec (repeat 65 1.0))] (value+grad compiled q)))
    (let [xs (run [64 0 64 0 0])
          bound (bind xs)]
      (aset ^doubles (first (:columns (first xs))) 0 900.0)
      (is (= [128.0 (assoc (vec (repeat 65 0.0)) 0 3.0 64 2.0)] (value+grad bound q))))
    (is (thrown? clojure.lang.ExceptionInfo (bind (run [0 65]))))
    (is (thrown? clojure.lang.ExceptionInfo (bind [(first rows) (assoc (last rows) :addresses (vec (reverse addresses)))])))
    (is (= [(reduce + q) (vec (repeat 65 1.0))] (value+grad compiled q)))))

(def oscillator
  (a/model [xs]
           (let [a (sample (d/normal 0 1) :id :a)]
             (loop [i 0 x 0.2]
               (if (< i (count xs))
                 (let [z (Math/tanh (+ (* a x) (nth xs i)))]
                   (observe (d/log-normal (Math/sin z) (Math/exp (Math/cos a))) 1.2 :id [:y i])
                   (recur (inc i) z))
                 x)))))

(deftest nonlinear-observation-scan
  (let [p (score/lower (anf/prepare oscillator))
        compile-inputs #(residual/specialize-folds p [%] 1000)
        compiled (raster/prepare-series (compile-inputs [0.2 -0.5]))]
    (doseq [xs [[] [1.0] (mapv #(Math/sin %) (range 40))]
            :let [bound ((:bind compiled) (compile-inputs xs))
                  reference #(score/joint p [xs] {:a %})]
            a [-1.2 0.0 0.5 2.1]
            :let [[value [gradient]] (value+grad bound [a])
                  h 1.0e-5
                  fd (/ (- (reference (+ a h)) (reference (- a h))) (* 2 h))]]
      (is (close? (reference a) value))
      (is (< (abs (- gradient fd)) 1.0e-6)))))
