import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar el dataset
df = pd.read_csv('./global-missing-migrants-dataset.csv')

# Verificar valores faltantes actuales
print("=== VALORES FALTANTES ACTUALES ===")
print(df.isnull().sum())
print("\n")

# Seleccionamos las 3 columnas a imputar
columnas_a_imputar = ['Number of Dead', 'Migration route', 'Coordinates']

print("=== ANÁLISIS DETALLADO DE CADA COLUMNA A IMPUTAR ===")
for columna in columnas_a_imputar:
    print(f"\n--- ANÁLISIS DE LA COLUMNA: {columna} ---")
    
    # Información básica
    print(f"Tipo de dato: {df[columna].dtype}")
    print(f"Cantidad de valores faltantes: {df[columna].isnull().sum()}")
    print(f"Porcentaje de valores faltantes: {(df[columna].isnull().sum() / len(df)) * 100:.2f}%")
    
    if columna == 'Number of Dead':
        # Análisis para columna numérica
        print(f"Valor mínimo: {df[columna].min()}")
        print(f"Valor máximo: {df[columna].max()}")
        print(f"Media: {df[columna].mean():.2f}")
        print(f"Mediana: {df[columna].median():.2f}")
        print(f"Moda: {df[columna].mode().iloc[0] if not df[columna].mode().empty else 'No hay moda'}")
        
        # Distribución de valores
        print("\nDistribución de valores (top 10):")
        print(df[columna].value_counts().head(10))
        
    else:
        # Análisis para columnas categóricas
        print(f"Cantidad de valores únicos: {df[columna].nunique()}")
        
        # Mostrar valores más frecuentes
        print("\nValores más frecuentes (top 10):")
        print(df[columna].value_counts().head(10))
        
        # Mostrar algunos ejemplos de valores faltantes
        print(f"\nEjemplos de filas con {columna} faltante:")
        filas_faltantes = df[df[columna].isnull()].head(3)
        for idx, row in filas_faltantes.iterrows():
            print(f"  Fila {idx}: Region of Origin: {row['Region of Origin']}, "
                  f"Region of Incident: {row['Region of Incident']}, "
                  f"Cause of Death: {row['Cause of Death']}")

print("\n" + "="*60)
print("=== ANÁLISIS COMPLETO ===")
print("="*60)

# PASO 3: Implementar función de imputación
print("\n=== PASO 3: IMPLEMENTACIÓN DE IMPUTACIÓN POR COMBINACIÓN ===")

def imputar_por_combinacion_region_tipo(df, columna_objetivo='Number of Dead'):
    """
    Función para imputar valores faltantes usando combinaciones de 
    Region of Origin + Incident Type
    
    Estrategia:
    1. Para cada combinación región+tipo, calcular la mediana
    2. Si la combinación tiene suficientes datos, usar esa mediana
    3. Si no hay datos para la combinación, usar mediana por región
    4. Si no hay datos para la región, usar mediana global
    """
    
    # Crear una copia para no modificar el original
    df_imputado = df.copy()
    
    # Calcular mediana global como respaldo final
    mediana_global = df[columna_objetivo].median()
    print(f"Mediana global de '{columna_objetivo}': {mediana_global}")
    
    # PASO 1: Imputación por combinación región + tipo
    print("\n--- Fase 1: Imputación por combinación región + tipo ---")
    
    # Agrupar por combinación y calcular medianas
    medianas_por_combinacion = df.groupby(['Region of Origin', 'Incident Type'])[columna_objetivo].median()
    
    # Contar cuántos valores se imputarán en esta fase
    imputados_fase1 = 0
    
    for idx, row in df[df[columna_objetivo].isnull()].iterrows():
        region = row['Region of Origin']
        tipo_incidente = row['Incident Type']
        
        # Buscar mediana para esta combinación específica
        if (region, tipo_incidente) in medianas_por_combinacion.index:
            mediana_combinacion = medianas_por_combinacion[(region, tipo_incidente)]
            if not pd.isna(mediana_combinacion):
                df_imputado.loc[idx, columna_objetivo] = mediana_combinacion
                imputados_fase1 += 1
    
    print(f"Valores imputados en Fase 1 (combinación específica): {imputados_fase1}")
    
    # PASO 2: Imputación por región (para los que quedaron faltantes)
    print("\n--- Fase 2: Imputación por región ---")
    
    # Calcular medianas por región
    medianas_por_region = df.groupby('Region of Origin')[columna_objetivo].median()
    
    imputados_fase2 = 0
    
    for idx, row in df_imputado[df_imputado[columna_objetivo].isnull()].iterrows():
        region = row['Region of Origin']
        
        # Buscar mediana para esta región
        if region in medianas_por_region.index:
            mediana_region = medianas_por_region[region]
            if not pd.isna(mediana_region):
                df_imputado.loc[idx, columna_objetivo] = mediana_region
                imputados_fase2 += 1
    
    print(f"Valores imputados en Fase 2 (por región): {imputados_fase2}")
    
    # PASO 3: Imputación con mediana global (para los casos restantes)
    print("\n--- Fase 3: Imputación con mediana global ---")
    
    imputados_fase3 = df_imputado[columna_objetivo].isnull().sum()
    df_imputado[columna_objetivo] = df_imputado[columna_objetivo].fillna(mediana_global)
    
    print(f"Valores imputados en Fase 3 (mediana global): {imputados_fase3}")
    
    return df_imputado, {
        'fase1': imputados_fase1,
        'fase2': imputados_fase2, 
        'fase3': imputados_fase3,
        'total': imputados_fase1 + imputados_fase2 + imputados_fase3
    }

# Aplicar la imputación
df_imputado, resultados_imputacion = imputar_por_combinacion_region_tipo(df)

print(f"\n=== RESULTADOS DE LA IMPUTACIÓN ===")
print(f"Total de valores imputados: {resultados_imputacion['total']}")
print(f"  - Fase 1 (combinación específica): {resultados_imputacion['fase1']}")
print(f"  - Fase 2 (por región): {resultados_imputacion['fase2']}")
print(f"  - Fase 3 (mediana global): {resultados_imputacion['fase3']}")

# PASO 4: Verificar resultados
print("\n=== PASO 4: VERIFICACIÓN DE RESULTADOS ===")
valores_faltantes_despues = df_imputado['Number of Dead'].isnull().sum()
print(f"Valores faltantes después de imputación: {valores_faltantes_despues}")

if valores_faltantes_despues == 0:
    print("✅ Todos los valores faltantes han sido imputados correctamente")
else:
    print("❌ Aún quedan valores faltantes")

print("\n" + "="*60)
print("=== IMPUTACIÓN DE MIGRATION ROUTE BASADA EN PATRONES GEOGRÁFICOS ===")
print("="*60)

def imputar_migration_route_patrones_geograficos(df):
    """
    Función para imputar valores faltantes en 'Migration route' usando patrones geográficos
    
    Estrategia:
    1. Analizar patrones existentes entre Region of Origin y Region of Incident
    2. Crear mapeo de rutas más comunes para cada combinación de regiones
    3. Imputar valores faltantes basados en el mapeo geográfico
    4. Usar estrategia de respaldo para combinaciones sin datos
    """
    
    # Crear una copia para no modificar el original
    df_imputado = df.copy()
    
    print("=== ANÁLISIS DE PATRONES GEOGRÁFICOS ===")
    
    # PASO 1: Analizar patrones existentes
    print("\n--- Paso 1: Identificando patrones entre regiones ---")
    
    # Filtrar datos completos para analizar patrones
    df_completos = df.dropna(subset=['Migration route', 'Region of Origin', 'Region of Incident'])
    print(f"Registros completos para análisis: {len(df_completos)}")
    
    # Crear mapeo de rutas más comunes por combinación de regiones
    print("\n--- Paso 2: Creando mapeo de rutas por combinación de regiones ---")
    
    # Agrupar por combinación de regiones y encontrar la ruta más frecuente
    rutas_por_combinacion = df_completos.groupby(['Region of Origin', 'Region of Incident'])['Migration route'].agg([
        ('count', 'count'),
        ('most_common', lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    ]).reset_index()
    
    # Filtrar combinaciones con suficientes datos (al menos 3 registros)
    rutas_confiables = rutas_por_combinacion[rutas_por_combinacion['count'] >= 3]
    print(f"Combinaciones de regiones con patrones confiables: {len(rutas_confiables)}")
    
    # Mostrar algunos ejemplos de patrones encontrados
    print("\nEjemplos de patrones geográficos identificados:")
    for i, row in rutas_confiables.head(10).iterrows():
        print(f"  {row['Region of Origin']} → {row['Region of Incident']}: {row['most_common']} ({row['count']} registros)")
    
    # Crear diccionario de mapeo para acceso rápido
    mapeo_rutas = {}
    for _, row in rutas_confiables.iterrows():
        key = (row['Region of Origin'], row['Region of Incident'])
        mapeo_rutas[key] = row['most_common']
    
    # PASO 3: Imputación basada en patrones geográficos
    print("\n--- Paso 3: Imputando valores faltantes ---")
    
    # Contar valores faltantes antes de imputación
    faltantes_antes = df['Migration route'].isnull().sum()
    print(f"Valores faltantes antes de imputación: {faltantes_antes}")
    
    # Contadores para seguimiento
    imputados_patrones = 0
    imputados_respaldo = 0
    sin_imputar = 0
    
    # Identificar registros con Migration route faltante
    registros_faltantes = df[df['Migration route'].isnull()]
    
    for idx, row in registros_faltantes.iterrows():
        region_origen = row['Region of Origin']
        region_incidente = row['Region of Incident']
        
        # Verificar si tenemos un patrón para esta combinación
        if pd.notna(region_origen) and pd.notna(region_incidente):
            
            # Buscar ruta específica para esta combinación
            key = (region_origen, region_incidente)
            
            if key in mapeo_rutas:
                # Imputar usando el patrón geográfico
                df_imputado.loc[idx, 'Migration route'] = mapeo_rutas[key]
                imputados_patrones += 1
            else:
                # Estrategia de respaldo: usar la ruta más común globalmente
                ruta_global_mas_comun = df_completos['Migration route'].mode().iloc[0] if not df_completos['Migration route'].mode().empty else None
                if pd.notna(ruta_global_mas_comun):
                    df_imputado.loc[idx, 'Migration route'] = ruta_global_mas_comun
                    imputados_respaldo += 1
                else:
                    sin_imputar += 1
        else:
            sin_imputar += 1
    
    # PASO 4: Verificar resultados
    print("\n--- Paso 4: Resultados de la imputación ---")
    
    faltantes_despues = df_imputado['Migration route'].isnull().sum()
    print(f"Valores faltantes después de imputación: {faltantes_despues}")
    print(f"Valores imputados usando patrones geográficos: {imputados_patrones}")
    print(f"Valores imputados usando estrategia de respaldo: {imputados_respaldo}")
    print(f"Valores que no pudieron ser imputados: {sin_imputar}")
    
    # Calcular porcentaje de mejora
    porcentaje_imputado = ((faltantes_antes - faltantes_despues) / faltantes_antes) * 100
    print(f"Porcentaje de valores faltantes imputados: {porcentaje_imputado:.2f}%")
    
    # Preparar resultados
    resultados = {
        'faltantes_antes': faltantes_antes,
        'faltantes_despues': faltantes_despues,
        'imputados_patrones': imputados_patrones,
        'imputados_respaldo': imputados_respaldo,
        'sin_imputar': sin_imputar,
        'porcentaje_imputado': porcentaje_imputado,
        'mapeo_utilizado': len(mapeo_rutas)
    }
    
    return df_imputado, resultados

# Aplicar la imputación para Migration route
print("\n=== APLICANDO IMPUTACIÓN PARA MIGRATION ROUTE ===")
df_imputado_route, resultados_route = imputar_migration_route_patrones_geograficos(df)

print(f"\n=== RESUMEN FINAL DE IMPUTACIÓN DE MIGRATION ROUTE ===")
print(f"Valores faltantes iniciales: {resultados_route['faltantes_antes']}")
print(f"Valores faltantes finales: {resultados_route['faltantes_despues']}")
print(f"Tasa de éxito de imputación: {resultados_route['porcentaje_imputado']:.2f}%")
print(f"Patrones geográficos utilizados: {resultados_route['mapeo_utilizado']}")

print("\n" + "="*60)
print("=== VERSIÓN SIMPLIFICADA DE IMPUTACIÓN DE MIGRATION ROUTE ===")
print("="*60)

def imputar_migration_route_simple(df):
    """
    Versión simplificada para imputar valores faltantes en 'Migration route'
    
    Estrategia simple:
    1. Encontrar la ruta más común para cada combinación de regiones
    2. Imputar directamente usando esos patrones
    3. Usar la ruta global más común como respaldo
    """
    
    # Crear copia del dataframe
    df_imputado = df.copy()
    
    print("=== IMPUTACIÓN SIMPLE DE MIGRATION ROUTE ===")
    
    # PASO 1: Obtener datos completos para análisis
    df_completos = df.dropna(subset=['Migration route', 'Region of Origin', 'Region of Incident'])
    print(f"Registros completos disponibles: {len(df_completos)}")
    
    # PASO 2: Crear mapeo simple de rutas por combinación de regiones
    print("\nCreando mapeo de rutas más comunes...")
    
    # Agrupar y obtener la ruta más frecuente para cada combinación
    rutas_comunes = df_completos.groupby(['Region of Origin', 'Region of Incident'])['Migration route'].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else None
    ).dropna()
    
    print(f"Se encontraron {len(rutas_comunes)} combinaciones región-origen → región-incidente con rutas definidas")
    
    # PASO 3: Imputación directa
    print("\nIniciando imputación...")
    
    # Contar valores faltantes antes
    faltantes_antes = df['Migration route'].isnull().sum()
    print(f"Valores faltantes antes: {faltantes_antes}")
    
    # Obtener la ruta más común global como respaldo
    ruta_global_comun = df_completos['Migration route'].mode().iloc[0] if not df_completos['Migration route'].mode().empty else None
    
    # Imputar cada valor faltante
    imputados = 0
    for idx, row in df[df['Migration route'].isnull()].iterrows():
        
        # Verificar si tenemos regiones para buscar patrón
        if pd.notna(row['Region of Origin']) and pd.notna(row['Region of Incident']):
            
            # Buscar ruta específica para esta combinación
            key = (row['Region of Origin'], row['Region of Incident'])
            
            if key in rutas_comunes:
                # Usar ruta específica para esta combinación
                df_imputado.loc[idx, 'Migration route'] = rutas_comunes[key]
                imputados += 1
            elif pd.notna(ruta_global_comun):
                # Usar ruta más común global como respaldo
                df_imputado.loc[idx, 'Migration route'] = ruta_global_comun
                imputados += 1
    
    # PASO 4: Resultados
    faltantes_despues = df_imputado['Migration route'].isnull().sum()
    porcentaje_imputado = ((faltantes_antes - faltantes_despues) / faltantes_antes) * 100
    
    print(f"\n=== RESULTADOS ===")
    print(f"Valores faltantes antes: {faltantes_antes}")
    print(f"Valores faltantes después: {faltantes_despues}")
    print(f"Valores imputados: {imputados}")
    print(f"Porcentaje de éxito: {porcentaje_imputado:.2f}%")
    
    # Mostrar algunos ejemplos de patrones encontrados
    print(f"\n=== EJEMPLOS DE PATRONES ENCONTRADOS ===")
    for i, ((origen, incidente), ruta) in enumerate(rutas_comunes.items()):
        if i < 5:  # Mostrar solo los primeros 5 ejemplos
            print(f"  {origen} → {incidente}: {ruta}")
        else:
            break
    
    return df_imputado, {
        'faltantes_antes': faltantes_antes,
        'faltantes_despues': faltantes_despues,
        'imputados': imputados,
        'porcentaje_imputado': porcentaje_imputado,
        'patrones_encontrados': len(rutas_comunes)
    }

# Aplicar la versión simplificada
print("\n=== APLICANDO VERSIÓN SIMPLIFICADA ===")
df_simple, resultados_simple = imputar_migration_route_simple(df)

print(f"\n=== RESUMEN VERSIÓN SIMPLIFICADA ===")
print(f"Éxito de imputación: {resultados_simple['porcentaje_imputado']:.2f}%")
print(f"Patrones geográficos utilizados: {resultados_simple['patrones_encontrados']}")
