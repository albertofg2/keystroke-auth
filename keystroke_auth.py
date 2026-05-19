#!/usr/bin/env python
"""
CIN - Práctica 3
Perfilado de usuario mediante biometría de comportamiento (dinámica de pulsaciones de teclado)

Este script implementa las Tareas 0, 1 y 2 de la práctica usando Python puro
(en lugar de un notebook):

- Tarea 0: carga, preprocesado, partición train/test y escalado
- Tarea 1: entrenamiento y comparación de varios algoritmos de clustering
- Tarea 2: uso del mejor k-means para identificación de usuario

Uso básico desde terminal:

    python keystroke_auth.py --mode all --csv-path DSL-StrongPasswordData.csv

Consulta el README_P3.md para más detalles.
"""

import argparse
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    v_measure_score,
    classification_report,
    confusion_matrix,
)


DATASET_URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"


def load_and_preprocess(
    csv_path: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 0,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    pd.Series,
    pd.Series,
    np.ndarray,
    List[str],
]:
    """
    Tarea 0: carga y preprocesamiento del dataset.

    - Carga el CSV (desde ruta local o URL por defecto).
    - Elimina las columnas 'sessionIndex' y 'rep'.
    - Codifica la columna 'subject' a enteros.
    - Separa en train/test.
    - Escala las características temporales.

    Devuelve:
        X_train_scaled, X_test_scaled, y_train, y_test, actual_labels, feature_cols
    """
    if csv_path:
        print(f"[INFO] Cargando dataset desde fichero local: {csv_path}")
        data = pd.read_csv(csv_path, header=0)
    else:
        print(f"[INFO] Cargando dataset desde URL: {DATASET_URL}")
        data = pd.read_csv(DATASET_URL, header=0)

    print(f"[INFO] Dataset cargado con forma: {data.shape}")

    # Eliminar columnas no numéricas irrelevantes para el modelo
    if {"sessionIndex", "rep"}.issubset(set(data.columns)):
        data = data.drop(columns=["sessionIndex", "rep"])
        print("[INFO] Columnas 'sessionIndex' y 'rep' eliminadas.")

    # Codificar 'subject' a enteros
    if data["subject"].dtype == object:
        le = LabelEncoder()
        data["subject"] = le.fit_transform(data["subject"])
        print("[INFO] Columna 'subject' codificada a enteros.")

    actual_labels = data["subject"].unique()

    # Partición train / test
    data_train, data_test = train_test_split(
        data, test_size=test_size, random_state=random_state
    )

    feature_cols = list(data.columns[1:])  # todas menos 'subject'
    X_train = data_train[feature_cols]
    y_train = data_train["subject"]

    X_test = data_test[feature_cols]
    y_test = data_test["subject"]

    print(f"[INFO] Tamaño train: {X_train.shape}, tamaño test: {X_test.shape}")

    # Escalado de características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("[INFO] Escalado de características completado.")

    return X_train_scaled, X_test_scaled, y_train, y_test, actual_labels, feature_cols


def evaluate_clustering_model(
    labels: np.ndarray,
    true_labels: pd.Series,
    X: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Calcula Silhouette, ARI y V-measure para unas etiquetas de cluster dadas.
    """
    if len(set(labels)) < 2:
        # Silhouette no está definido para 1 solo cluster
        return float("nan"), float("nan"), float("nan")

    sil = silhouette_score(X, labels)
    ari = adjusted_rand_score(true_labels, labels)
    v = v_measure_score(true_labels, labels)
    return sil, ari, v


def run_clustering_experiments(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    k_values: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Tarea 1: entrena varios algoritmos de clustering para distintos valores de k:

    - KMeans
    - GaussianMixture
    - AgglomerativeClustering

    y calcula silhouette, ARI y V-measure para cada configuración.

    Devuelve:
        df_results: DataFrame con columnas [modelo, k, silhouette, ARI, V_measure]
        best_info: diccionario con información del mejor modelo según V-measure
    """
    if k_values is None:
        k_values = [20, 30, 40, 50, 60]

    results = []
    best_info = None  # guardará dict con info del mejor modelo

    for k in k_values:
        print(f"\n[INFO] Probando k = {k}")

        # 1) K-means
        kmeans = KMeans(n_clusters=k, random_state=0)
        km_labels = kmeans.fit_predict(X_train_scaled)
        sil, ari, v = evaluate_clustering_model(km_labels, y_train, X_train_scaled)
        results.append(("kmeans", k, sil, ari, v))
        if best_info is None or (not np.isnan(v) and v > best_info["V_measure"]):
            best_info = {
                "modelo": "kmeans",
                "k": k,
                "silhouette": sil,
                "ARI": ari,
                "V_measure": v,
            }

        # 2) Gaussian Mixture
        gmm = GaussianMixture(n_components=k, random_state=0)
        gmm_labels = gmm.fit_predict(X_train_scaled)
        sil, ari, v = evaluate_clustering_model(gmm_labels, y_train, X_train_scaled)
        results.append(("gmm", k, sil, ari, v))
        if not np.isnan(v) and v > best_info["V_measure"]:
            best_info = {
                "modelo": "gmm",
                "k": k,
                "silhouette": sil,
                "ARI": ari,
                "V_measure": v,
            }

        # 3) Clustering aglomerativo
        agg = AgglomerativeClustering(n_clusters=k)
        agg_labels = agg.fit_predict(X_train_scaled)
        sil, ari, v = evaluate_clustering_model(agg_labels, y_train, X_train_scaled)
        results.append(("agglomerative", k, sil, ari, v))
        if not np.isnan(v) and v > best_info["V_measure"]:
            best_info = {
                "modelo": "agglomerative",
                "k": k,
                "silhouette": sil,
                "ARI": ari,
                "V_measure": v,
            }

    df_results = pd.DataFrame(
        results,
        columns=["modelo", "k", "silhouette", "ARI", "V_measure"],
    )

    print("\n[INFO] Resultados de Tarea 1:")
    print(df_results)
    print("\n[INFO] Mejor modelo (según V-measure):")
    print(best_info)

    return df_results, best_info


def evaluate_kmeans_as_classifier(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    actual_labels: np.ndarray,
    df_results: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Tarea 2: usa SOLO k-means para identificar usuarios.

    Pasos:
        1) Seleccionar la mejor configuración de k-means según V-measure.
        2) Entrenar k-means con ese k sobre todo X_train_scaled.
        3) Para cada clusterId, asociar el usuario mayoritario (perfil de usuario).
        4) Predecir clusterId para X_test_scaled, convertir a usuario, y evaluar.
    """
    df_kmeans = df_results[df_results["modelo"] == "kmeans"].copy()
    if df_kmeans.empty:
        raise ValueError(
            "df_results no contiene filas para modelo 'kmeans'. "
            "Asegúrate de haber ejecutado primero run_clustering_experiments."
        )

    best_row = df_kmeans.sort_values("V_measure", ascending=False).iloc[0]
    best_k = int(best_row["k"])
    print(f"\n[INFO] Mejor k para k-means (según V-measure): {best_k}")

    # Entrenamos modelo final con ese k
    kmeans_final = KMeans(n_clusters=best_k, random_state=0)
    train_cluster_ids = kmeans_final.fit_predict(X_train_scaled)

    # Construir diccionario clusterId -> usuario mayoritario
    cluster_to_user: Dict[int, int] = {}
    for cid in np.unique(train_cluster_ids):
        indices = np.where(train_cluster_ids == cid)[0]
        usuarios_cluster = y_train.iloc[indices]
        majority_user = usuarios_cluster.value_counts().idxmax()
        cluster_to_user[cid] = majority_user

    print(f"[INFO] Diccionario cluster_to_user construido con {len(cluster_to_user)} clusters.")

    # Predecir en test
    test_cluster_ids = kmeans_final.predict(X_test_scaled)
    y_pred = np.array([cluster_to_user[cid] for cid in test_cluster_ids])

    acc = np.mean(y_pred == y_test)
    print(f"\n[INFO] Accuracy en test (identificación de usuario): {acc:.4f}\n")
    print("[INFO] Classification report:\n")
    print(classification_report(y_test, y_pred))

    # Matriz de confusión (no se grafica aquí para que el script sea 100% de consola)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(actual_labels))
    print("[INFO] Matriz de confusión (forma):", cm.shape)

    metrics = {
        "accuracy": acc,
        "confusion_matrix": cm,
        "best_kmeans_k": best_k,
    }
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIN P3 - Perfilado de usuario con biometría de comportamiento"
    )
    parser.add_argument(
        "--mode",
        choices=["tarea0", "tarea1", "tarea2", "all"],
        default="all",
        help="Qué parte de la práctica ejecutar.",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Ruta local al CSV del dataset. Si se omite, se intentará descargar desde la URL original.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporción del conjunto de test (por defecto 0.2).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Tarea 0: siempre necesaria para el resto
    print("========== TAREA 0: carga y preprocesamiento ==========")
    X_train_scaled, X_test_scaled, y_train, y_test, actual_labels, feature_cols = (
        load_and_preprocess(csv_path=args.csv_path, test_size=args.test_size)
    )

    if args.mode == "tarea0":
        print("[INFO] Solo se ha ejecutado la Tarea 0.")
        return

    # Tarea 1
    print("\n========== TAREA 1: clustering y creación de perfiles ==========")
    df_results, best_info = run_clustering_experiments(X_train_scaled, y_train)

    # Guardar resultados por si se quieren analizar aparte
    df_results.to_csv("clustering_results.csv", index=False)
    print("[INFO] Resultados de clustering guardados en 'clustering_results.csv'.")

    if args.mode == "tarea1":
        print("[INFO] Solo se han ejecutado las Tareas 0 y 1.")
        return

    # Tarea 2
    print("\n========== TAREA 2: evaluación en identificación de usuario ==========")
    metrics = evaluate_kmeans_as_classifier(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        actual_labels,
        df_results,
    )
    print("[INFO] Métricas finales Tarea 2:")
    print(metrics)


if __name__ == "__main__":
    main()
