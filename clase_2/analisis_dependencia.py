import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Cargar el dataset
df = pd.read_csv('global-missing-migrants-dataset.csv')

# Mostrar información básica del dataset
print("=== INFORMACIÓN BÁSICA DEL DATASET ===")
print(f"Total de registros: {len(df)}")
print(f"Columnas disponibles: {list(df.columns)}")
print()

# Verificar valores nulos en las columnas de interés
print("=== VALORES NULOS ===")
print("Valores nulos en 'Number of Dead':", df['Number of Dead'].isnull().sum())
print("Valores nulos en 'Region of Origin':", df['Region of Origin'].isnull().sum())
print("Valores nulos en 'Region of Incident':", df['Region of Incident'].isnull().sum())
print()

# Limpiar datos - eliminar filas con valores nulos en las columnas clave
df_clean = df.dropna(subset=['Number of Dead', 'Region of Origin', 'Region of Incident'])
print(f"Registros después de limpiar valores nulos: {len(df_clean)}")
print()

# Convertir 'Number of Dead' a numérico
df_clean['Number of Dead'] = pd.to_numeric(df_clean['Number of Dead'], errors='coerce')
df_clean = df_clean.dropna(subset=['Number of Dead'])
df_clean['Number of Dead'] = df_clean['Number of Dead'].astype(int)

print("=== ANÁLISIS DESCRIPTIVO ===")
print(f"Estadísticas de 'Number of Dead':")
print(df_clean['Number of Dead'].describe())
print()

# Análisis 1: Relación entre 'Number of Dead' y 'Region of Origin'
print("=== ANÁLISIS 1: NUMBER OF DEAD vs REGION OF ORIGIN ===")
origin_stats = df_clean.groupby('Region of Origin')['Number of Dead'].agg(['count', 'mean', 'median', 'std', 'sum'])
origin_stats = origin_stats.sort_values('count', ascending=False)
print("Estadísticas por Región de Origen:")
print(origin_stats.head(10))  # Mostrar las 10 regiones con más incidentes
print()

# Análisis 2: Relación entre 'Number of Dead' y 'Region of Incident'
print("=== ANÁLISIS 2: NUMBER OF DEAD vs REGION OF INCIDENT ===")
incident_stats = df_clean.groupby('Region of Incident')['Number of Dead'].agg(['count', 'mean', 'median', 'std', 'sum'])
incident_stats = incident_stats.sort_values('count', ascending=False)
print("Estadísticas por Región de Incidente:")
print(incident_stats.head(10))  # Mostrar las 10 regiones con más incidentes
print()

# Prueba de ANOVA para determinar si hay diferencias significativas entre regiones
print("=== PRUEBA ESTADÍSTICA: ANOVA ===")

# ANOVA para Region of Origin
origin_groups = [group['Number of Dead'].values for name, group in df_clean.groupby('Region of Origin')]
if len(origin_groups) > 1:
    f_stat_origin, p_value_origin = stats.f_oneway(*origin_groups)
    print(f"ANOVA para Region of Origin:")
    print(f"  F-statistic: {f_stat_origin:.4f}")
    print(f"  p-value: {p_value_origin:.4f}")
    if p_value_origin < 0.05:
        print("  → Hay diferencias significativas entre regiones de origen (p < 0.05)")
    else:
        print("  → No hay diferencias significativas entre regiones de origen (p >= 0.05)")
    print()

# ANOVA para Region of Incident
incident_groups = [group['Number of Dead'].values for name, group in df_clean.groupby('Region of Incident')]
if len(incident_groups) > 1:
    f_stat_incident, p_value_incident = stats.f_oneway(*incident_groups)
    print(f"ANOVA para Region of Incident:")
    print(f"  F-statistic: {f_stat_incident:.4f}")
    print(f"  p-value: {p_value_incident:.4f}")
    if p_value_incident < 0.05:
        print("  → Hay diferencias significativas entre regiones de incidente (p < 0.05)")
    else:
        print("  → No hay diferencias significativas entre regiones de incidente (p >= 0.05)")
    print()

# Análisis de correlación (usando variables categóricas codificadas)
print("=== ANÁLISIS DE CORRELACIÓN ===")
# Crear variables dummy para las regiones
origin_dummies = pd.get_dummies(df_clean['Region of Origin'], prefix='origin')
incident_dummies = pd.get_dummies(df_clean['Region of Incident'], prefix='incident')

# Calcular correlación con Number of Dead para las principales regiones
correlations_origin = {}
for col in origin_dummies.columns:
    corr = df_clean['Number of Dead'].corr(origin_dummies[col])
    if abs(corr) > 0.1:  # Mostrar solo correlaciones significativas
        correlations_origin[col] = corr

correlations_incident = {}
for col in incident_dummies.columns:
    corr = df_clean['Number of Dead'].corr(incident_dummies[col])
    if abs(corr) > 0.1:  # Mostrar solo correlaciones significativas
        correlations_incident[col] = corr

print("Correlaciones significativas con Region of Origin:")
for col, corr in sorted(correlations_origin.items(), key=lambda x: abs(x[1]), reverse=True)[:5]:
    print(f"  {col}: {corr:.4f}")

print("\nCorrelaciones significativas con Region of Incident:")
for col, corr in sorted(correlations_incident.items(), key=lambda x: abs(x[1]), reverse=True)[:5]:
    print(f"  {col}: {corr:.4f}")

print("\n=== CONCLUSIONES ===")
print("Basado en el análisis:")
print(f"1. Region of Origin: {'DEPENDENCIA SIGNIFICATIVA' if p_value_origin < 0.05 else 'NO HAY DEPENDENCIA SIGNIFICATIVA'}")
print(f"2. Region of Incident: {'DEPENDENCIA SIGNIFICATIVA' if p_value_incident < 0.05 else 'NO HAY DEPENDENCIA SIGNIFICATIVA'}")

if p_value_origin < 0.05 or p_value_incident < 0.05:
    print("\nLa columna 'Number of Dead' sí depende de las regiones analizadas.")
else:
    print("\nNo se encontró evidencia estadística de que 'Number of Dead' dependa de las regiones analizadas.")
