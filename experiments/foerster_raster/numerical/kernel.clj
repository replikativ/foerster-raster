(ns foerster-raster.numerical.kernel
  "Compiled reverse AD for closed, compiler-generated forms only."
  (:require [raster.ad.reverse :as rev]
            [raster.arrays]
            [raster.core]
            [raster.numeric]))

(defn build-kernel [form]
  ;; Compiled reverse AD currently requires a named deftm. Keep the
  ;; generated Vars out of caller namespaces, even on a compiler error.
  (let [name (gensym "foerster_raster.generated.kernel")]
    (try
      (binding [*ns* (create-ns name)]
        (clojure.core/refer 'clojure.core)
        (eval form)
        (let [f (rev/value+grad (ns-resolve *ns* 'kernel) :wrt [0] :compile? true)]
          (when-not (::rev/compiled? (meta f))
            (throw (ex-info "Raster declined compiled reverse AD"
                            {:reason :uncompiled :failure (::rev/compile-failure (meta f))})))
          f))
      (finally (remove-ns name)))))
