-- =============================================================================
-- Pulse Analytics — Esquema PostgreSQL 16 (Cloud SQL)
-- Soporta:
--   1. Almacenamiento persistente de noticias multi-activo y resultados del Ensemble
--   2. Series OHLCV de precios USDT (Binance 1h y 1m)
--   3. Control de última fecha consultada (sync_estado) para ingesta incremental inclusive
--   4. Bitácora auditable (sync_historial) de ingesta y análisis con el Ensemble
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. TABLA: noticias
--    Cada fila representa un par (titular, activo_objetivo).
--    Si un titular menciona BTC y ETH, genera 2 filas con distinto activo_objetivo.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS noticias (
    id                      BIGSERIAL PRIMARY KEY,
    pair_id                 VARCHAR(64),
    dedup_hash              CHAR(64)        NOT NULL,   -- SHA-256(activo_objetivo | url_norm | texto_norm)
    activo_objetivo         VARCHAR(8)      NOT NULL CHECK (activo_objetivo IN ('BTC', 'ETH', 'SOL')),
    activos_detectados      VARCHAR(32),                -- ej. 'BTC,ETH'
    multi_activo            BOOLEAN         NOT NULL DEFAULT FALSE,

    -- Contenido y metadatos de la noticia
    texto_evaluar_revisado  TEXT            NOT NULL,
    fuente_simulada         VARCHAR(180),               -- Nombre del medio (Reuters, CoinDesk, etc.)
    url                     TEXT,
    timestamp_utc           TIMESTAMPTZ     NOT NULL,
    origen_fuente           VARCHAR(40)     NOT NULL DEFAULT 'google_news_rss',
    idioma                  VARCHAR(8)      NOT NULL DEFAULT 'en' CHECK (idioma IN ('es', 'en')),
    idioma_detectado        VARCHAR(8),

    -- Máquina de estados y resultado del Modelo Ensemble (Op4 + Op5A + Op5B)
    estado_analisis         VARCHAR(16)     NOT NULL DEFAULT 'pendiente'
                                            CHECK (estado_analisis IN ('pendiente', 'analizado', 'error')),
    sentimiento             VARCHAR(8)      CHECK (sentimiento IN ('pos', 'neu', 'neg')),
    confianza               REAL,
    prob_neg                REAL,
    prob_neu                REAL,
    prob_pos                REAL,
    voto_finbert            VARCHAR(8),
    voto_xlm                VARCHAR(8),
    voto_mdeberta           VARCHAR(8),
    modelo_version          VARCHAR(40)     DEFAULT 'ensemble_op6_v1',
    inference_ms            REAL,
    analizado_en            TIMESTAMPTZ,

    -- Auditoría
    creado_en               TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    actualizado_en          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    -- Clave de unicidad para UPSERT (evita duplicados por activo)
    CONSTRAINT uq_noticias_activo_dedup UNIQUE (activo_objetivo, dedup_hash)
);

-- Índice principal del dashboard (velocímetros, ventanas 1m..6M, segmentos y modal)
CREATE INDEX IF NOT EXISTS idx_noticias_dashboard
    ON noticias (activo_objetivo, timestamp_utc DESC)
    WHERE estado_analisis = 'analizado';

-- Índice parcial para el botón "Analizar pendientes" (lectura instantánea de la cola)
CREATE INDEX IF NOT EXISTS idx_noticias_pendientes
    ON noticias (timestamp_utc DESC)
    WHERE estado_analisis = 'pendiente';

-- Índice auxiliar por fecha global e idioma
CREATE INDEX IF NOT EXISTS idx_noticias_fecha_idioma
    ON noticias (timestamp_utc DESC, idioma);


-- -----------------------------------------------------------------------------
-- 2. TABLA: precios_usdt
--    Velas OHLCV de Binance (1h y 1m) con clave compuesta para UPSERT directo.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS precios_usdt (
    activo_objetivo         VARCHAR(8)      NOT NULL CHECK (activo_objetivo IN ('BTC', 'ETH', 'SOL')),
    intervalo_base          VARCHAR(4)      NOT NULL CHECK (intervalo_base IN ('1m', '1h')),
    timestamp_utc           TIMESTAMPTZ     NOT NULL,
    par                     VARCHAR(16)     NOT NULL,   -- BTCUSDT, ETHUSDT, SOLUSDT
    open                    DOUBLE PRECISION NOT NULL,
    high                    DOUBLE PRECISION NOT NULL,
    low                     DOUBLE PRECISION NOT NULL,
    close                   DOUBLE PRECISION NOT NULL,
    volume                  DOUBLE PRECISION NOT NULL,
    actualizado_en          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    PRIMARY KEY (activo_objetivo, intervalo_base, timestamp_utc)
);

CREATE INDEX IF NOT EXISTS idx_precios_lookup
    ON precios_usdt (activo_objetivo, intervalo_base, timestamp_utc DESC);


-- -----------------------------------------------------------------------------
-- 3. TABLA: sync_estado
--    Guarda la última fecha consultada (watermark) por proceso/fuente.
--    Permite saber desde qué fecha (inclusive) pedir noticias nuevas y evita
--    ejecuciones simultáneas (estado = 'en_progreso').
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sync_estado (
    proceso                 VARCHAR(50)     PRIMARY KEY, -- ej. 'google_news_BTC', 'google_news_ETH', 'google_news_SOL', 'binance_1h', 'binance_1m', 'ensemble_batch'
    ultima_fecha_datos_utc  TIMESTAMPTZ,                 -- Último timestamp cubierto (se consulta >= esta fecha)
    ultima_ejecucion_utc    TIMESTAMPTZ,                 -- Cuándo se ejecutó por última vez el botón
    ultimo_estado           VARCHAR(20)     NOT NULL DEFAULT 'ok'
                                            CHECK (ultimo_estado IN ('ok', 'en_progreso', 'error')),
    registros_nuevos        INTEGER         NOT NULL DEFAULT 0,
    registros_actualizados  INTEGER         NOT NULL DEFAULT 0,
    mensaje                 TEXT,
    actualizado_en          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- Semilla inicial de procesos monitoreados
INSERT INTO sync_estado (proceso, ultimo_estado, mensaje) VALUES
    ('google_news_BTC', 'ok', 'Pendiente de carga inicial'),
    ('google_news_ETH', 'ok', 'Pendiente de carga inicial'),
    ('google_news_SOL', 'ok', 'Pendiente de carga inicial'),
    ('binance_1h',      'ok', 'Pendiente de carga inicial'),
    ('binance_1m',      'ok', 'Pendiente de carga inicial'),
    ('ensemble_batch',  'ok', 'Pendiente de carga inicial')
ON CONFLICT (proceso) DO NOTHING;


-- -----------------------------------------------------------------------------
-- 4. TABLA: sync_historial
--    Bitácora completa de cada solicitud ejecutada desde el frontend
--    ("Actualizar noticias" y "Analizar pendientes con Ensemble").
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sync_historial (
    id                      BIGSERIAL       PRIMARY KEY,
    tipo_operacion          VARCHAR(32)     NOT NULL
                                            CHECK (tipo_operacion IN ('ingesta_noticias', 'ingesta_precios', 'analisis_ensemble')),
    activo_objetivo         VARCHAR(8)      NOT NULL DEFAULT 'ALL', -- 'BTC', 'ETH', 'SOL' o 'ALL'
    fecha_desde_utc         TIMESTAMPTZ,
    fecha_hasta_utc         TIMESTAMPTZ,
    iniciado_en             TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    finalizado_en           TIMESTAMPTZ,
    duracion_ms             INTEGER,
    total_leidos            INTEGER         NOT NULL DEFAULT 0,
    total_insertados        INTEGER         NOT NULL DEFAULT 0,
    total_actualizados      INTEGER         NOT NULL DEFAULT 0,
    total_duplicados        INTEGER         NOT NULL DEFAULT 0,
    total_errores           INTEGER         NOT NULL DEFAULT 0,
    estado                  VARCHAR(20)     NOT NULL DEFAULT 'en_progreso'
                                            CHECK (estado IN ('en_progreso', 'ok', 'error')),
    detalle                 JSONB
);

CREATE INDEX IF NOT EXISTS idx_sync_historial_reciente
    ON sync_historial (tipo_operacion, iniciado_en DESC);
