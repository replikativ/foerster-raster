(ns foerster-raster.numerical.ordered
  "Raster CPU adapter for verified Foerster numerical regions. Only the
  operation vocabulary and buffer indices enter code generation."
  (:require [foerster-raster.numerical.kernel :as kernel]
            [org.replikativ.foerster.ordered.numeric :as numeric]))

(defn- kernel-form [body width]
  (let [cols (mapv #(symbol (str "c" %)) (range width))
        signature (into '[theta :- (Array double) cnt :- Long]
                        (mapcat #(vector % :- '(Array double)) cols))]
    (letfn [(emit [[op x y]]
              (case op
                :literal x
                :theta (list 'raster.arrays/aget 'theta x)
                :column (list 'raster.arrays/aget (cols x) 'i)
                :square (list 'let ['z (emit x)] '(raster.numeric/* z z))
                (:add :subtract :multiply :divide)
                (list (case op :add 'raster.numeric/+ :subtract 'raster.numeric/-
                            :multiply 'raster.numeric/* :divide 'raster.numeric//)
                      (emit x) (emit y))))]
      (list 'raster.core/deftm 'kernel signature :- 'Double
            (list 'loop '[i 0 s 0.0]
                  (list 'if '(< i (int cnt))
                        (list 'let ['term (emit (second body))]
                              '(recur (inc i) (raster.numeric/+ s term)))
                        's))))))

(defn- layout [region]
  (let [{:keys [columns addresses body]} (numeric/verify! region)]
    ;; JVM functions accept 20 positional arguments, including theta and count.
    (when (> (count columns) 18)
      (throw (ex-info "Region exceeds CPU kernel arity" {:reason :kernel-arity})))
    [(count addresses) (count columns) body]))

(defn prepare
  "Compile a layout once. Bind independently owned data to the same code
  without retaining the original dataset. Active coordinates follow the
  returned addresses on each binding. Values are in natural coordinates."
  [region]
  (let [[dimension width body :as key] (layout region)
        f (kernel/build-kernel (kernel-form body width))
        bind (fn [{:keys [size columns addresses] :as next-region}]
               (when-not (= key (layout next-region))
                 (throw (ex-info "New numerical layout" {:reason :new-layout})))
               {:addresses addresses
                :value+grad
                (fn [^doubles theta]
                  (when-not (= dimension (alength theta))
                    (throw (ex-info "Wrong parameter count" {:reason :dimension})))
                  (let [[score grad] (apply f theta size columns)]
                    (when-not (and (Double/isFinite (double score))
                                   (= dimension (count grad))
                                   (every? #(Double/isFinite (double %)) grad))
                      (throw (ex-info "Invalid numerical evaluation" {:reason :numerical-range})))
                    [score grad]))})]
    (assoc (bind region) :bind bind)))
