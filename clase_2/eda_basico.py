import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración para visualizaciones
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)

# Cargar el dataset
print("Cargando el dataset...")
df = pd.read_csv('./global-missing-migrants-dataset.csv')

print("="*60)
print("ANÁLISIS EXPLORATORIO DE DATOS (EDA) BÁSICO")
print("="*60)

# 1. ESTRUCTURA BÁSICA DEL DATASET
print("\n1. ESTRUCTURA BÁSICA DEL DATASET")
print("-" * 40)
print(f"Dimensiones del dataset: {df.shape}")
print(f"Número de filas: {df.shape[0]}")
print(f"Número de columnas: {df.shape[1]}")

print("\nPrimeras 5 filas del dataset:")
print(df.head())

print("\nNombres de las columnas:")
print(df.columns.tolist())

print("\nInformación general del dataset:")
df.info()

# 2. ANÁLISIS DE TIPOS DE DATOS
print("\n2. ANÁLISIS DE TIPOS DE DATOS")
print("-" * 40)
tipos_datos = df.dtypes.value_counts()
print("Distribución de tipos de datos:")
print(tipos_datos)

print("\nColumnas por tipo de dato:")
for dtype in df.dtypes.unique():
    columnas_tipo = df.select_dtypes(include=[dtype]).columns.tolist()
    print(f"\n{dtype}: {columnas_tipo}")

# 3. ANÁLISIS ESTADÍSTICO DESCRIPTIVO
print("\n3. ANÁLISIS ESTADÍSTICO DESCRIPTIVO")
print("-" * 40)

# Columnas numéricas
columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"Columnas numéricas: {columnas_numericas}")

if columnas_numericas:
    print("\nEstadísticas descriptivas para columnas numéricas:")
    print(df[columnas_numericas].describe())

# Columnas categóricas
columnas_categoricas = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nColumnas categóricas: {columnas_categoricas}")

for columna in columnas_categoricas:
    print(f"\nAnálisis de la columna '{columna}':")
    print(f"  - Valores únicos: {df[columna].nunique()}")
    print(f"  - Valores más frecuentes:")
    print(df[columna].value_counts().head(5))

# 4. ANÁLISIS DE VALORES FALTANTES
print("\n4. ANÁLISIS DE VALORES FALTANTES")
print("-" * 40)

valores_faltantes = df.isnull().sum()
porcentaje_faltantes = (valores_faltantes / len(df)) * 100

df_faltantes = pd.DataFrame({
    'Valores Faltantes': valores_faltantes,
    'Porcentaje (%)': porcentaje_faltantes
}).sort_values('Porcentaje (%)', ascending=False)

print("Resumen de valores faltantes:")
print(df_faltantes)

print(f"\nTotal de columnas con valores faltantes: {(df_faltantes['Valores Faltantes'] > 0).sum()}")
print(f"Columnas sin valores faltantes: {(df_faltantes['Valores Faltantes'] == 0).sum()}")

# 5. ANÁLISIS DE DUPLICADOS
print("\n5. ANÁLISIS DE DUPLICADOS")
print("-" * 40)
duplicados = df.duplicated().sum()
print(f"Número de filas duplicadas: {duplicados}")

if duplicados > 0:
    print("\nFilas duplicadas:")
    print(df[df.duplicated()])

# 6. VISUALIZACIONES BÁSICAS
print("\n6. CREANDO VISUALIZACIONES BÁSICAS")
print("-" * 40)

# Crear figura con subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Análisis Exploratorio de Datos - Dataset de Migrantes', fontsize=16)

# Gráfico 1: Valores faltantes por columna
ax1 = axes[0, 0]
valores_faltantes_plot = df.isnull().sum()
valores_faltantes_plot = valores_faltantes_plot[valores_faltantes_plot > 0].sort_values(ascending=True)
if len(valores_faltantes_plot) > 0:
    valores_faltantes_plot.plot(kind='barh', ax=ax1, color='coral')
    ax1.set_title('Valores Faltantes por Columna')
    ax1.set_xlabel('Número de Valores Faltantes')
else:
    ax1.text(0.5, 0.5, 'No hay valores faltantes', ha='center', va='center', transform=ax1.transAxes)
    ax1.set_title('Valores Faltantes por Columna')

# Gráfico 2: Distribución de columnas numéricas (si existen)
ax2 = axes[0, 1]
if columnas_numericas:
    # Seleccionar la primera columna numérica para distribución
    primera_numerica = columnas_numericas[0]
    df[primera_numerica].hist(bins=30, ax=ax2, color='skyblue', alpha=0.7)
    ax2.set_title(f'Distribución de {primera_numerica}')
    ax2.set_xlabel(primera_numerica)
    ax2.set_ylabel('Frecuencia')
else:
    ax2.text(0.5, 0.5, 'No hay columnas numéricas', ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title('Distribución de Columnas Numéricas')

# Gráfico 3: Top 10 valores más frecuentes en la primera columna categórica
ax3 = axes[1, 0]
if columnas_categoricas:
    primera_categorica = columnas_categoricas[0]
    top_valores = df[primera_categorica].value_counts().head(10)
    top_valores.plot(kind='bar', ax=ax3, color='lightgreen')
    ax3.set_title(f'Top 10 Valores - {primera_categorica}')
    ax3.set_xlabel(primera_categorica)
    ax3.set_ylabel('Frecuencia')
    ax3.tick_params(axis='x', rotation=45)
else:
    ax3.text(0.5, 0.5, 'No hay columnas categóricas', ha='center', va='center', transform=ax3.transAxes)
    ax3.set_title('Top Valores - Columnas Categóricas')

# Gráfico 4: Matriz de correlación (si hay suficientes columnas numéricas)
ax4 = axes[1, 1]
if len(columnas_numericas) > 1:
    matriz_correlacion = df[columnas_numericas].corr()
    sns.heatmap(matriz_correlacion, annot=True, cmap='coolwarm', center=0, ax=ax4)
    ax4.set_title('Matriz de Correlación')
else:
    ax4.text(0.5, 0.5, 'No hay suficientes columnas\nnuméricas para correlación', 
             ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('Matriz de Correlación')

plt.tight_layout()
plt.savefig('eda_basico_visualizaciones.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. ANÁLISIS ADICIONAL ESPECÍFICO
print("\n7. ANÁLISIS ADICIONAL ESPECÍFICO")
print("-" * 40)

# Análisis de la columna 'Number of Dead' si existe
if 'Number of Dead' in df.columns:
    print("\nAnálisis detallado de 'Number of Dead':")
    print(f"  - Total de muertes registradas: {df['Number of Dead'].sum()}")
    print(f"  - Promedio de muertes por incidente: {df['Number of Dead'].mean():.2f}")
    print(f"  - Mediana de muertes: {df['Number of Dead'].median():.2f}")
    print(f"  - Máximo número de muertes en un incidente: {df['Number of Dead'].max()}")
    print(f"  - Incidentes con 0 muertes: {(df['Number of Dead'] == 0).sum()}")

# Análisis de rutas de migración si existe
if 'Migration route' in df.columns:
    print(f"\nAnálisis de 'Migration route':")
    print(f"  - Número de rutas únicas: {df['Migration route'].nunique()}")
    print("  - Rutas más comunes:")
    print(df['Migration route'].value_counts().head(10))

# Análisis de regiones si existen
if 'Region of Origin' in df.columns:
    print(f"\nAnálisis de 'Region of Origin':")
    print(f"  - Regiones de origen únicas: {df['Region of Origin'].nunique()}")
    print("  - Regiones de origen más comunes:")
    print(df['Region of Origin'].value_counts().head(10))

if 'Region of Incident' in df.columns:
    print(f"\nAnálisis de 'Region of Incident':")
    print(f"  - Regiones de incidente únicas: {df['Region of Incident'].nunique()}")
    print("  - Regiones de incidente más comunes:")
    print(df['Region of Incident'].value_counts().head(10))

print("\n" + "="*60)
print("EDA BÁSICO COMPLETADO")
print("="*60)
print(f"El análisis ha sido guardado como 'eda_basico_visualizaciones.png'")
