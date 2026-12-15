(ns foerster-raster.numerical.scan-tape
  "Allocation experiment only. Finite dense scalar scans with constant
  initial conditions. No mutation, control flow or handler operations."
  (:require [clojure.walk :as walk]
            [foerster-raster.numerical.ordered :as ordered]
            [foerster-raster.numerical.kernel :as kernel]
            [raster.ad.templates :as ad]))

(defn- names-for [prefix n] (vec (repeatedly n #(gensym prefix))))

(defn- step-graph [roots leaves]
  (let [ops (atom [])]
    (letfn [(visit [[op a b :as term]]
              (if-let [lookup (leaves op)]
                (lookup a)
                (let [f (case op :add '+ :subtract '- :multiply '* :square '*
                              :divide '/ :log 'Math/log)
                      x (visit a)
                      args (case op :square [x x] :log [x] [x (visit b)])
                      y (gensym "primal")]
                  (swap! ops conj [y f args])
                  y)))]
      (let [results (mapv visit roots)] [results @ops]))))

(defn- accumulate [m [x dx]]
  (if-let [prev (get m x)] (assoc m x (list '+ prev dx)) (assoc m x dx)))

(defn- pullback [ops results seeds targets]
  (let [[bindings adj]
        (reduce (fn [[bs m] [y f args]]
                  (let [[ctx ds] (ad/instantiate-template-ctx
                                  (ad/get-template f) args y (m y)
                                  {:bindings [] :gensym-fn gensym})]
                    [(into bs (:bindings ctx)) (reduce accumulate m (map vector args ds))]))
                [[] (reduce accumulate {} (map vector results seeds))] (reverse ops))
        grads (mapv #(get adj % 0.0) targets)
        refs #(filter symbol? (tree-seq coll? seq %))
        ;; Slice the template bindings backward before deciding what to save.
        [live needed] (reduce (fn [[bs used] [x rhs :as pair]]
                                (if (used x)
                                  [(conj bs pair) (into (disj used x) (refs rhs))]
                                  [bs used]))
                              ['() (set (refs grads))] (reverse (partition 2 bindings)))]
    [(walk/postwalk-replace '{raster.numeric/+ + raster.numeric/- -
                              raster.numeric/* * raster.numeric// /}
                            (vec (mapcat identity live))) grads needed]))

(defn- tape-form [[dim width body [_ _ init step out] input-width]]
  (when-not (= :ordered-scan (first body)) (throw (ex-info "Expected a scan" {})))
  (let [n (count (rest init))
        states (names-for "s" n)
        params (names-for "p" dim)
        cols (names-for "c" width)
        xs (names-for "input" input-width)
        seeds (names-for "ds" n)
        acc (names-for "dp" dim)
        starts (assoc (mapv (fn [[op x]] (case op :literal (double x) :column (cols x)))
                            (rest init)) out '(double initial))
        [results ops] (step-graph (rest step) {:theta params :input xs :carry states
                                               :column cols :literal double})
        [back grads needed] (pullback ops results seeds (into states params))
        saved (filterv needed (concat states xs (map first ops)))
        buffers (names-for "tape" (count saved))
        loads (fn [names source] (mapcat (fn [x i] [x (source i)]) names (range)))
        arrays (mapv #(with-meta % {:tag 'doubles}) (names-for "arr" input-width))]
    {:saved (count saved)
     :form
     `(fn [~(with-meta 'theta {:tag 'doubles}) ~'initial ~'region]
        (let [~'fold (get (:folds ~'region) ~(second (second body)))
              ~'len (long (:size ~'fold))
              ~@(loads arrays #(list 'nth '(:columns fold) %))
              ~@(loads params #(list 'aget 'theta %))
              ~@(loads cols #(list 'aget (with-meta (list 'nth '(:columns region) %) {:tag 'doubles}) 0))
              ~@(mapcat #(vector % '(double-array len)) buffers)
              ~'score (loop [~'i 0 ~@(interleave states starts)]
                        (if (< ~'i ~'len)
                          (let [~@(loads xs #(list 'aget (arrays %) 'i))
                                ~@(mapcat (fn [[y f args]] [y (cons f args)]) ops)]
                            ~@(map (fn [buf x] (list 'aset buf 'i x)) buffers saved)
                            (recur (inc ~'i) ~@results))
                          ~(states out)))]
          (loop [~'j (dec ~'len)
                 ~@(interleave seeds (assoc (vec (repeat n 0.0)) out 1.0))
                 ~@(interleave acc (repeat 0.0))]
            (if (neg? ~'j)
              [~'score (double-array [~@acc])]
              (let [~@(loads saved #(list 'aget (buffers %) 'j)) ~@back]
                (recur (dec ~'j) ~@(take n grads)
                       ~@(map #(list '+ %1 %2) acc (drop n grads))))))))}))

(defn prepare [regions]
  (#'ordered/compile-series kernel/build-kernel regions false
   (fn [_ layout] (eval (:form (tape-form layout))))))
