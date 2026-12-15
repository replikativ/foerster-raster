(ns foerster-raster.numerical.kernel
  "Compiled reverse AD for closed, compiler-generated forms only."
  (:require [raster.ad.reverse :as rev]
            [raster.arrays]
            [raster.core]
            [raster.numeric]))

(defn with-kernel [form compile!]
  ;; Compiled reverse AD currently requires a named deftm. Keep the
  ;; generated Vars out of caller namespaces, even on a compiler error.
  (let [name (gensym "foerster_raster.generated.kernel")]
    (try
      (binding [*ns* (create-ns name)]
        (clojure.core/refer 'clojure.core)
        (eval form)
        (compile! (ns-resolve *ns* 'kernel)))
      (finally (remove-ns name)))))

(defn- compile-kernel [form wrt]
  (with-kernel form
    (fn [kernel]
      (let [f (rev/value+grad kernel :wrt wrt :compile? true)]
        (when-not (::rev/compiled? (meta f))
          (throw (ex-info "Raster declined compiled reverse AD"
                          {:reason :uncompiled :failure (::rev/compile-failure (meta f))})))
        f))))

(defn build-kernel
  ([form] (compile-kernel form [0]))
  ([form wrt] (compile-kernel form wrt)))
