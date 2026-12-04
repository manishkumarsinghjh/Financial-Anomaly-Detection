import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { apiClient } from './api/client'
import {
  CandlestickSeries,
  createChart,
  createSeriesMarkers,
  HistogramSeries,
} from 'lightweight-charts'

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import './App.css'
import FundamentalAnalysis from './FundamentalAnalysis'

const TICKERS = [
  ['RELIANCE.NS', 'Reliance Industries'],
  ['TCS.NS', 'TCS'],
  ['INFY.NS', 'Infosys'],
  ['HDFCBANK.NS', 'HDFC Bank'],
  ['ICICIBANK.NS', 'ICICI Bank'],
  ['SBIN.NS', 'State Bank of India'],
  ['ITC.NS', 'ITC'],
  ['BHARTIARTL.NS', 'Bharti Airtel'],
  ['^NSEI', 'NIFTY 50'],
]

const INTERVALS = ['1m', '3m', '5m', '15m', '30m', '1h', '4h', '1D', '1W', '1M']

const PERIODS = [
  { value: '1m', label: '1 Month', months: 1 },
  { value: '3m', label: '3 Months', months: 3 },
  { value: '6m', label: '6 Months', months: 6 },
  { value: '1y', label: '1 Year', months: 12 },
  { value: '5y', label: '5 Years', months: 60 },
]

const CATEGORY_COLORS = ['#ff6577', '#f59e0b', '#a78bfa', '#38bdf8', '#50d49a']

const toDate = (value) => {
  const stringValue = String(value || '')
  return new Date(stringValue.includes('T') ? stringValue : `${stringValue}T00:00:00Z`)
}

const toChartTime = (value) => Math.floor(toDate(value).getTime() / 1000)

const formatShortDate = (value) => {
  if (!value) return ''
  return new Intl.DateTimeFormat('en-IN', {
    day: '2-digit', month: 'short', year: '2-digit', timeZone: 'UTC',
  }).format(toDate(value))
}

const formatLongDate = (value) => {
  if (!value) return 'Unknown date'
  return new Intl.DateTimeFormat('en-IN', {
    day: '2-digit', month: 'long', year: 'numeric', timeZone: 'UTC',
  }).format(toDate(value))
}

const formatMetric = (value, maximumFractionDigits = 2) => {
  const numericValue = Number(value)
  if (!Number.isFinite(numericValue)) return 'N/A'
  return numericValue.toLocaleString('en-IN', { maximumFractionDigits })
}

const MARKETS = { NS: ['NSE', '₹'], BO: ['BSE', '₹'], L: ['LSE', 'GBp '], T: ['TSE', '¥'], HK: ['HKEX', 'HK$'] }
const marketFor = (symbol = '') => {
  if (symbol.startsWith('^')) return ['Index', '']
  return symbol.includes('.') ? MARKETS[symbol.split('.').pop()] || ['Other', ''] : ['US', '$']
}
// shortcut: one currency per screen, set when a ticker finishes loading; pass it as a prop if two tickers are ever shown together.
let currencyPrefix = '₹'

const formatCurrency = (value) => {
  const numericValue = Number(value)
  if (!Number.isFinite(numericValue)) return 'N/A'
  return `${currencyPrefix}${numericValue.toLocaleString('en-IN', {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
  })}`
}

const getCategories = (reason = '') => reason
  .split(',').map((category) => category.trim()).filter(Boolean)

const filterNewsView = (articles, view, hasHistoricalEvent) => articles.filter((article) => {
  if (view === 'Latest') return true
  if (view === 'Historical News') return hasHistoricalEvent
  if (view === 'Company News') return ['Company announcements', 'Earnings and financial results', 'Regulatory announcements'].includes(article.category)
  return ['Sector news', 'Macro-economic events', 'Global market events'].includes(article.category)
})

const calculateVolatility = (returns, index, windowSize = 20) => {
  const values = returns
    .slice(Math.max(0, index - windowSize + 1), index + 1)
    .filter((value) => Number.isFinite(value))
  if (values.length < 2) return null

  const mean = values.reduce((sum, value) => sum + value, 0) / values.length
  const variance = values.reduce(
    (sum, value) => sum + ((value - mean) ** 2), 0,
  ) / values.length
  return Math.sqrt(variance)
}

const getPeriodStart = (latestDate, periodValue) => {
  const period = PERIODS.find(({ value }) => value === periodValue)
  if (!period || !latestDate) return null
  const start = toDate(latestDate)
  start.setUTCMonth(start.getUTCMonth() - period.months)
  return start
}

const isDateInBounds = (date, bounds) => {
  const current = toDate(date)
  if (bounds.from && current < bounds.from) return false
  if (bounds.to && current > bounds.to) return false
  return true
}

// memo: typing in the ticker search must not re-render the heavy charts.
const CandlestickChart = memo(function CandlestickChart({ data, onSelect }) {
  const containerRef = useRef(null)
  const [hover, setHover] = useState(null)

  useEffect(() => {
    const container = containerRef.current
    if (!container || !data.length) return undefined

    const chart = createChart(container, {
      width: container.clientWidth,
      height: 430,
      layout: { background: { color: '#111827' }, textColor: '#9ca3af' },
      grid: { vertLines: { color: '#202b3b' }, horzLines: { color: '#202b3b' } },
      crosshair: { mode: 0 },
      rightPriceScale: { borderColor: '#334155' },
      timeScale: { borderColor: '#334155', timeVisible: true, secondsVisible: false },
    })
    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#50d49a', downColor: '#ff6577', borderUpColor: '#50d49a',
      borderDownColor: '#ff6577', wickUpColor: '#50d49a', wickDownColor: '#ff6577',
    })
    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' }, priceScaleId: '', color: '#64748b',
    })
    volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } })

    const candles = data.map((item) => ({
      time: toChartTime(item.date), open: Number(item.open), high: Number(item.high),
      low: Number(item.low), close: Number(item.close),
    }))
    candleSeries.setData(candles)
    volumeSeries.setData(data.map((item) => ({
      time: toChartTime(item.date), value: Number(item.volume) || 0,
      color: Number(item.close) >= Number(item.open) ? '#2f8f6b99' : '#b44a5c99',
    })))

    const markers = createSeriesMarkers(candleSeries, data.filter((item) => item.anomalyDetails).map((item) => ({
      time: toChartTime(item.date), position: 'aboveBar', color: '#ff6577', shape: 'circle', text: 'A',
    })))
    const findPoint = (time) => data.find((item) => toChartTime(item.date) === Number(time))
    const handleCrosshair = (param) => {
      if (!param.time || !param.point) { setHover(null); return }
      const point = findPoint(param.time)
      const candle = param.seriesData.get(candleSeries)
      if (!point || !candle) { setHover(null); return }
      setHover({ point, x: Math.min(Math.max(param.point.x + 12, 10), container.clientWidth - 260), y: Math.max(param.point.y - 20, 10), candle })
    }
    const handleClick = (param) => {
      if (!param.time) return
      const point = findPoint(param.time)
      if (point?.anomalyDetails) onSelect(point.anomalyDetails)
    }
    chart.subscribeCrosshairMove(handleCrosshair)
    chart.subscribeClick(handleClick)
    chart.timeScale().fitContent()

    const resizeObserver = new ResizeObserver(() => chart.applyOptions({ width: container.clientWidth }))
    resizeObserver.observe(container)
    return () => {
      resizeObserver.disconnect()
      markers.detach()
      chart.remove()
    }
  }, [data, onSelect])

  return (
    <div className="candlestick-wrapper" ref={containerRef}>
      {hover && (
        <div className="market-tooltip" style={{ left: hover.x, top: hover.y }}>
          <strong>{formatLongDate(hover.point.date)}</strong>
          <span>O {formatCurrency(hover.candle.open)} · H {formatCurrency(hover.candle.high)}</span>
          <span>L {formatCurrency(hover.candle.low)} · C {formatCurrency(hover.candle.close)}</span>
          <span>Volume {formatMetric(hover.point.volume, 0)}</span>
          {hover.point.anomalyDetails && <em>Potential anomaly — click for details</em>}
        </div>
      )}
    </div>
  )
})

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const point = payload[0].payload
  const anomaly = point.anomalyDetails

  return (
    <div className="chart-tooltip">
      <p className="chart-tooltip-date">{formatLongDate(label)}</p>
      <p>Closing price: <strong>{formatCurrency(point.price)}</strong></p>
      <p>Daily return: <strong>{formatMetric(point.dailyReturn)}%</strong></p>
      <p>Volume: <strong>{formatMetric(point.volume, 0)}</strong></p>
      {anomaly && (
        <div className="chart-tooltip-anomaly">
          <strong>Detected anomaly</strong>
          <span>{anomaly.reason || 'Unusual market activity'}</span>
          <small>Click the marker or table row for full details.</small>
        </div>
      )}
    </div>
  )
}

function AnalyticsTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const title = label ? formatLongDate(label) : payload[0]?.payload?.name || 'Analytics'
  return (
    <div className="chart-tooltip">
      <p className="chart-tooltip-date">{title}</p>
      {payload.map((item) => (
        <p key={item.dataKey}>
          {item.name || item.dataKey}: <strong>{formatMetric(item.value)}</strong>
        </p>
      ))}
    </div>
  )
}

function ChartLegend() {
  return (
    <div className="chart-legend">
      <span><i className="legend-line" /> Historical price</span>
      <span><i className="legend-dot" /> Detected anomaly</span>
    </div>
  )
}

function AnomalyDot({ cx, cy, payload, onSelect }) {
  if (cx == null || cy == null || !payload?.anomalyDetails) return null
  return (
    <circle
      cx={cx} cy={cy} r={5} fill="#ff6577" stroke="#ffd1d6" strokeWidth={1}
      className="anomaly-marker" role="button" tabIndex={0}
      aria-label={`Open anomaly details for ${formatLongDate(payload.date)}`}
      onClick={(event) => { event.stopPropagation(); onSelect(payload.anomalyDetails) }}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault(); onSelect(payload.anomalyDetails)
        }
      }}
    />
  )
}

function AnomalyDetailsModal({ anomaly, stockName, marketData, news, newsLoading, investigation, investigationLoading, onClose, onLabel }) {
  if (!anomaly) return null

  const eventIndex = marketData.findIndex((item) => item.date === anomaly.date)
  const previousDay = eventIndex > 0 ? marketData[eventIndex - 1] : null
  const nextDay = eventIndex >= 0 ? marketData[eventIndex + 1] : null
  const eventWindow = eventIndex >= 0
    ? marketData.slice(Math.max(0, eventIndex - 5), eventIndex + 6)
    : []

  const metrics = [
    ['Open', formatCurrency(anomaly.open)],
    ['High', formatCurrency(anomaly.high)],
    ['Low', formatCurrency(anomaly.low)],
    ['Closing price', formatCurrency(anomaly.price)],
    ['Daily return', `${formatMetric(anomaly.dailyReturn)}%`],
    ['Volume', formatMetric(anomaly.volume, 0)],
    ['Volume change', `${formatMetric(anomaly.volumeChange)}%`],
    ['Volume ratio', `${formatMetric(anomaly.volumeRatio)}x`],
    ['Volatility (20)', formatMetric(anomaly.volatility)],
    ['Anomaly score', formatMetric(anomaly.anomalyScore, 4)],
    ['Hybrid score', formatMetric(anomaly.hybridScore, 4)],
    ['Severity', anomaly.severity || 'N/A'],
    ['Detector agreement', anomaly.detectorAgreement == null ? 'N/A' : `${anomaly.detectorAgreement}/3`],
  ]

  return (
    <div className="modal-backdrop" onClick={onClose} role="presentation">
      <section className="anomaly-modal" role="dialog" aria-modal="true" aria-labelledby="anomaly-modal-title" onClick={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <div>
            <p className="eyebrow">Anomaly investigation</p>
            <h2 id="anomaly-modal-title">{formatLongDate(anomaly.date)}</h2>
            <span>{stockName} · flagged market observation</span>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="Close anomaly details">×</button>
        </div>
        <div className="detail-investigation-heading"><span>ANOMALY DETAILS</span><strong>{stockName} · {formatLongDate(anomaly.date)}</strong></div>
        <div className="detail-metrics">
          <div className="detail-metric"><span>Ticker</span><strong>{stockName}</strong></div>
          <div className="detail-metric"><span>Anomaly category</span><strong>{anomaly.category || anomaly.reason || 'Unusual market activity'}</strong></div>
          {metrics.map(([label, value]) => (
            <div className="detail-metric" key={label}><span>{label}</span><strong>{value}</strong></div>
          ))}
        </div>
        <div className="detail-reason">
          <span>Investigation reason</span>
          <strong>{anomaly.reason || 'Unusual market activity'}</strong>
          <p>This observation was flagged because its available market metrics deviated from the model&apos;s learned normal pattern. The label is an analytical interpretation, not proof of fraud or a prediction.</p>
          <div className="label-controls"><span>Manual label</span><select defaultValue="" onChange={(event) => event.target.value && onLabel(event.target.value, anomaly)}><option value="">Select verified label</option><option>True Anomaly</option><option>Normal Market Movement</option><option>Earnings/Event Driven</option><option>Market-Wide Movement</option><option>Data Error</option><option>Uncertain</option></select></div>
        </div>
        {investigationLoading ? <div className="investigation-state">Building evidence-based investigation from historical market data...</div> : investigation?.error ? <div className="investigation-state error">Investigation unavailable: {investigation.message}</div> : investigation && <div className="investigation-report">
          <div className="investigation-report-heading"><span>AI-READY INVESTIGATION REPORT</span><strong className={`confidence confidence-${String(investigation.report?.confidence || 'Insufficient Evidence').toLowerCase().replaceAll(' ', '-')}`}>{investigation.report?.confidence || 'Insufficient Evidence'}</strong></div>
          <div className="investigation-summary"><span>EXECUTIVE SUMMARY</span><p>{investigation.report?.executive_summary}</p></div>
          <div className="evidence-grid">{[['Anomaly return', investigation.metrics?.anomaly_day_return, '%'], ['Previous return', investigation.metrics?.previous_day_return, '%'], ['5-day return', investigation.metrics?.five_day_return, '%'], ['20-day return', investigation.metrics?.twenty_day_return, '%'], ['Price gap', investigation.metrics?.price_gap_percent, '%'], ['Relative volume', investigation.metrics?.relative_volume, 'x'], ['Volatility', investigation.metrics?.volatility, '%'], ['Price range', investigation.metrics?.price_range_percent, '%']].map(([label, value, suffix]) => <div className="evidence-card" key={label}><span>{label}</span><strong>{value == null ? 'N/A' : `${formatMetric(value)}${suffix}`}</strong></div>)}</div>
          <div className="investigation-subsection"><h3>Market evidence</h3><p className="investigation-labels">{investigation.classifications?.length ? investigation.classifications.join(' · ') : 'No additional classification available.'}</p><div className="benchmark-list">{investigation.benchmarks?.length ? investigation.benchmarks.map((item) => <span key={item.ticker}>{item.name}: {item.return == null ? 'N/A' : `${formatMetric(item.return)}%`}</span>) : <span>Benchmark comparison unavailable.</span>}</div></div>
          <div className="investigation-subsection"><h3>Company events</h3>{investigation.company_events?.length ? investigation.company_events.map((event) => <p key={`${event.type}-${event.date}`}><strong>{event.type}</strong> · {event.detail}</p>) : <p>Company event data unavailable for this date.</p>}</div>
          <div className="investigation-subsection"><h3>Possible explanations</h3>{investigation.report?.possible_explanations?.map((item) => <p key={item.label}><strong>{item.label}</strong> — {item.basis} <small>{item.type}</small></p>)}</div>
          {investigation.explainability && <div className="investigation-subsection"><h3>Explainability</h3><p><strong>{investigation.explainability.anomaly_category}</strong> · Severity: {investigation.explainability.severity} · Confidence: {investigation.explainability.explanation_confidence}</p><div className="explanation-list">{investigation.explainability.observations?.map((item) => <span key={item.feature}>{item.feature}: {formatMetric(item.robust_z_score, 2)} robust Z ({item.direction})</span>)}</div><p>{investigation.explainability.hypotheses?.[0]?.statement}</p></div>}
          <div className="investigation-subsection"><h3>Alternative explanations</h3><p>{investigation.report?.alternative_explanations?.join(' · ')}</p></div>
          {investigation.report?.limitations?.length ? <div className="investigation-subsection limitations"><h3>Data limitations</h3><p>{investigation.report.limitations.join(' · ')}</p></div> : null}
        </div>}
        <div className="event-comparison">
          <div><span>Previous market day</span><strong>{previousDay ? `${formatShortDate(previousDay.date)} · ${formatCurrency(previousDay.close)}` : 'N/A'}</strong></div>
          <div><span>Next market day</span><strong>{nextDay ? `${formatShortDate(nextDay.date)} · ${formatCurrency(nextDay.close)}` : 'N/A'}</strong></div>
        </div>
        {eventWindow.length > 1 && <div className="detail-mini-chart"><span>Price around event</span><ResponsiveContainer width="100%" height={150}><LineChart data={eventWindow}><XAxis dataKey="date" hide /><YAxis domain={['auto', 'auto']} hide /><Tooltip content={<AnalyticsTooltip />} /><Line type="monotone" dataKey="close" stroke="#38bdf8" strokeWidth={2} dot={false} /></LineChart></ResponsiveContainer></div>}
        <div className="detail-news">
          <div className="detail-news-heading"><span>NEWS AROUND THIS ANOMALY</span><small>{formatLongDate(anomaly.date)} ± 1 day · Correlation, not causation</small></div>
          {newsLoading ? <p className="news-state">Loading news for this anomaly date...</p> : news.error ? <p className="news-state error">Unable to load date-specific news: {news.message}</p> : news.data?.length ? news.data.map((article) => <a className="news-item" href={article.url} target="_blank" rel="noreferrer" key={`${article.url}-${article.published_at}`}><strong>{article.headline}</strong><span>{article.source || 'News source'} · {article.published_at ? formatLongDate(article.published_at) : 'Publication time unavailable'} · {article.sentiment || 'Neutral'}</span><small>Relevance: {article.relevance_label || 'Medium'}{article.time_difference_hours != null ? ` · ${article.time_difference_hours}h from anomaly` : ''}</small><p>{article.summary || 'Open the article for details.'}</p></a>) : <p className="news-state">{news.message || 'No relevant news found around this anomaly date.'}</p>}
        </div>
      </section>
    </div>
  )
}

const PriceChart = memo(function PriceChart({ data, visibleStockData, onSelect }) {
  return (
        <section className="chart-section"><div className="section-heading"><div><h2>Stock Analysis</h2><p>{visibleStockData.length} observations in selected range</p></div><span>{data.stock} · {data.interval}</span></div><div className="stock-chart-container"><div className="chart-info"><h3>{data.stock} Stock Price</h3><p>Latest Price: {formatCurrency(data.latest_price)}</p></div>{visibleStockData.length ? <ResponsiveContainer width="100%" height={380}><LineChart data={visibleStockData} margin={{ top: 20, right: 20, left: 0, bottom: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="#2d3748" /><XAxis dataKey="date" tickFormatter={formatShortDate} tick={{ fill: '#9ca3af', fontSize: 12 }} tickLine={false} axisLine={false} minTickGap={40} /><YAxis domain={['auto', 'auto']} tick={{ fill: '#9ca3af', fontSize: 12 }} tickLine={false} axisLine={false} /><Tooltip content={<ChartTooltip />} shared={false} cursor={{ stroke: '#64748b' }} /><Legend content={<ChartLegend />} /><Line type="monotone" dataKey="price" stroke="#38bdf8" strokeWidth={2} dot={false} activeDot={{ r: 5 }} name="Price" /><Line type="monotone" dataKey="anomalyPrice" stroke="transparent" strokeWidth={0} connectNulls={false} dot={(props) => <AnomalyDot {...props} onSelect={onSelect} />} activeDot={{ r: 7, fill: '#ff6577', stroke: '#ffffff', strokeWidth: 2 }} name="Anomaly" /></LineChart></ResponsiveContainer> : <div className="chart-empty-state">No stock observations match the active filters.</div>}</div></section>
  )
})

const MarketAnalytics = memo(function MarketAnalytics({ visibleStockData, categoryData, timelineData }) {
  return (
        <section className="analytics-section"><div className="section-heading"><div><h2>Market Analytics</h2><p>Derived from the selected historical records and anomaly events.</p></div></div><div className="analytics-grid">
          <div className="analytics-card analytics-card-wide"><h3>Daily Returns</h3><ResponsiveContainer width="100%" height={250}><LineChart data={visibleStockData}><CartesianGrid strokeDasharray="3 3" stroke="#2d3748" /><XAxis dataKey="date" tickFormatter={formatShortDate} tick={{ fill: '#9ca3af', fontSize: 11 }} tickLine={false} axisLine={false} minTickGap={40} /><YAxis tick={{ fill: '#9ca3af', fontSize: 11 }} tickLine={false} axisLine={false} /><Tooltip content={<AnalyticsTooltip />} /><Line type="monotone" dataKey="dailyReturn" name="Return %" stroke="#50d49a" dot={false} connectNulls /></LineChart></ResponsiveContainer></div>
          <div className="analytics-card analytics-card-wide"><h3>Trading Volume</h3><ResponsiveContainer width="100%" height={250}><BarChart data={visibleStockData}><CartesianGrid strokeDasharray="3 3" stroke="#2d3748" /><XAxis dataKey="date" tickFormatter={formatShortDate} tick={{ fill: '#9ca3af', fontSize: 11 }} tickLine={false} axisLine={false} minTickGap={40} /><YAxis tick={{ fill: '#9ca3af', fontSize: 11 }} tickLine={false} axisLine={false} /><Tooltip content={<AnalyticsTooltip />} /><Bar dataKey="volume" name="Volume" fill="#a78bfa" /></BarChart></ResponsiveContainer></div>
          <div className="analytics-card"><h3>Anomaly Categories</h3>{categoryData.length ? <ResponsiveContainer width="100%" height={250}><PieChart><Pie data={categoryData} dataKey="count" nameKey="name" cx="50%" cy="50%" outerRadius={82} label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}>{categoryData.map((item, index) => <Cell key={item.name} fill={CATEGORY_COLORS[index % CATEGORY_COLORS.length]} />)}</Pie><Tooltip content={<AnalyticsTooltip />} /></PieChart></ResponsiveContainer> : <div className="analytics-empty-state">No category data for the active filters.</div>}</div>
          <div className="analytics-card"><h3>Anomaly Timeline</h3>{timelineData.length ? <ResponsiveContainer width="100%" height={250}><BarChart data={timelineData}><CartesianGrid strokeDasharray="3 3" stroke="#2d3748" /><XAxis dataKey="month" tick={{ fill: '#9ca3af', fontSize: 11 }} tickLine={false} axisLine={false} /><YAxis allowDecimals={false} tick={{ fill: '#9ca3af', fontSize: 11 }} tickLine={false} axisLine={false} /><Tooltip content={<AnalyticsTooltip />} /><Bar dataKey="count" name="Anomalies" fill="#ff6577" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer> : <div className="analytics-empty-state">No anomaly timeline data.</div>}</div>
        </div></section>
  )
})

function App() {
  const [view, setView] = useState('anomaly')
  const [data, setData] = useState(null)
  const [stockData, setStockData] = useState([])
  const [anomalyRecords, setAnomalyRecords] = useState([])
  const [ticker, setTicker] = useState('RELIANCE.NS')
  const [interval, setInterval] = useState('1D')
  const [detectionMode, setDetectionMode] = useState('Balanced')
  const [tickerQuery, setTickerQuery] = useState('')
  const [tickerSearchOpen, setTickerSearchOpen] = useState(false)
  const [marketFilter, setMarketFilter] = useState('All')
  const [tickerOptions, setTickerOptions] = useState(TICKERS.map(([symbol, name]) => ({ symbol, name, market: 'All' })))
  const [tickerSearchLoading, setTickerSearchLoading] = useState(false)
  const [tickerSearchProvider, setTickerSearchProvider] = useState('')
  const [tickerSearchError, setTickerSearchError] = useState('')
  const [marketOptions, setMarketOptions] = useState(['All', 'India', 'USA', 'UK', 'Japan', 'Hong Kong'])
  const [news, setNews] = useState({ available: false, message: '', data: [] })
  const [newsLoadedKey, setNewsLoadedKey] = useState('')
  const [investigation, setInvestigation] = useState(null)
  const [investigationLoadedKey, setInvestigationLoadedKey] = useState('')
  const [newsSentiment, setNewsSentiment] = useState('All')
  const [newsView, setNewsView] = useState('Latest')
  const [newsRefresh, setNewsRefresh] = useState(0)
  const [search, setSearch] = useState('')
  const [period, setPeriod] = useState('all')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [category, setCategory] = useState('all')
  const [sortKey, setSortKey] = useState('date')
  const [sortDirection, setSortDirection] = useState('desc')
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(10)
  const [selectedAnomaly, setSelectedAnomaly] = useState(null)
  const [loadedMarketKey, setLoadedMarketKey] = useState('')
  const [marketError, setMarketError] = useState('')
  const [error, setError] = useState(null)
  const hasMarketDataRef = useRef(false)

  useEffect(() => {
    apiClient.get('/markets')
      .then(({ data: response }) => setMarketOptions(response.data.map((item) => item.name)))
      .catch(() => {})
  }, [])

  useEffect(() => {
    const timer = setTimeout(() => {
      setTickerSearchLoading(true)
      setTickerSearchError('')
      apiClient.get('/search-tickers', { params: { q: tickerQuery, market: marketFilter, limit: 100 } })
        .then(({ data: response }) => {
          setTickerOptions(response.data || [])
          setTickerSearchProvider(response.provider || '')
        })
        .catch((searchError) => setTickerSearchError(searchError.response?.data?.detail || 'Ticker search unavailable'))
        .finally(() => setTickerSearchLoading(false))
    }, 250)
    return () => clearTimeout(timer)
  }, [marketFilter, tickerQuery])

  useEffect(() => {
    const requestKey = `${ticker}:${interval}:${detectionMode}`
    let activeRequest = true
    apiClient.get('/market', { params: { ticker, interval, detection_mode: detectionMode } })
      .then(({ data: market }) => {
        if (!activeRequest) return
        const stockArray = market.data || []
        const anomalies = (market.anomalies || []).map((item) => ({
          date: item.Date,
          open: Number(item.Open),
          high: Number(item.High),
          low: Number(item.Low),
          price: Number(item.Close),
          close: Number(item.Close),
          volume: Number(item.Volume),
          dailyReturn: item.Daily_Return,
          volumeChange: item.Volume_Change,
          volumeRatio: item.Volume_Ratio,
          volatility: item.Volatility_20,
          anomalyScore: item.Anomaly_Score,
          hybridScore: item.hybrid_anomaly_score,
          severity: item.anomaly_severity,
          detectorAgreement: item.detector_agreement,
          iforestScore: item.iforest_score,
          robustScore: item.robust_score,
          changePointScore: item.change_point_score,
          reason: item.Investigation,
          category: item.Investigation,
        }))
        const anomaliesByDate = new Map(anomalies.map((item) => [item.date, item]))
        const sortedStock = stockArray
          .filter((item) => item.Date && Number.isFinite(Number(item.Close)))
          .sort((left, right) => toDate(left.Date) - toDate(right.Date))
        const returns = sortedStock.map((item, index) => item.Daily_Return ?? (index === 0
          ? null
          : ((Number(item.Close) - Number(sortedStock[index - 1].Close)) / Number(sortedStock[index - 1].Close)) * 100))
        const formattedStock = sortedStock.map((item, index) => {
          const anomaly = anomaliesByDate.get(item.Date)
          return {
            date: item.Date,
            open: Number(item.Open),
            high: Number(item.High),
            low: Number(item.Low),
            price: Number(item.Close),
            close: Number(item.Close),
            volume: Number(item.Volume),
            dailyReturn: returns[index],
            volatility: item.Volatility_20 ?? calculateVolatility(returns, index),
            anomalyPrice: anomaly?.price ?? null,
            anomalyDetails: anomaly ?? null,
          }
        })
        currencyPrefix = marketFor(market.ticker)[1]
        setData({ stock: market.ticker, name: market.name, interval: market.interval, ...market.summary })
        setAnomalyRecords(anomalies)
        setStockData(formattedStock)
        hasMarketDataRef.current = true
        setLoadedMarketKey(requestKey)
        setMarketError('')
        setError(null)
      })
      .catch((err) => {
        if (!activeRequest) return
        console.error('API Error:', err)
        const message = err.response?.data?.detail || err.message
        setMarketError(`${ticker} · ${interval}: ${message}`)
        if (!hasMarketDataRef.current) setError(message)
        setLoadedMarketKey(requestKey)
      })
    return () => { activeRequest = false }
  }, [ticker, interval, detectionMode])

  useEffect(() => {
    const newsKey = selectedAnomaly ? `${ticker}:${selectedAnomaly.date}` : `${ticker}:latest`
    let activeRequest = true
    apiClient.get('/news', {
      params: {
        ticker,
        date: selectedAnomaly?.date.slice(0, 10),
        window_days: selectedAnomaly ? 1 : 7,
        sentiment: newsSentiment,
      },
    })
      .then(({ data: newsResponse }) => {
        if (!activeRequest) return
        setNews({ ...newsResponse, data: filterNewsView(newsResponse.data || [], newsView, Boolean(selectedAnomaly)) })
        setNewsLoadedKey(newsKey)
      })
      .catch((newsError) => {
        if (!activeRequest) return
        setNews({ available: false, error: true, message: newsError.response?.data?.detail || newsError.message, data: [] })
        setNewsLoadedKey(newsKey)
      })

    return () => { activeRequest = false }
  }, [newsRefresh, newsSentiment, newsView, selectedAnomaly, ticker])

  useEffect(() => {
    if (!selectedAnomaly) {
      return undefined
    }
    const investigationKey = `${ticker}:${selectedAnomaly.date}:${interval}`
    let activeRequest = true
      apiClient.get('/investigate', {
      params: { ticker, date: selectedAnomaly.date, interval },
    })
      .then(({ data: result }) => {
        if (!activeRequest) return
        setInvestigation(result)
        setInvestigationLoadedKey(investigationKey)
      })
      .catch((investigationError) => {
        if (!activeRequest) return
        setInvestigation({ error: true, message: investigationError.response?.data?.detail || investigationError.message })
        setInvestigationLoadedKey(investigationKey)
      })
    return () => { activeRequest = false }
  }, [interval, selectedAnomaly, ticker])

  const latestDate = stockData[stockData.length - 1]?.date || data?.latest_date
  const selectedNewsKey = selectedAnomaly ? `${ticker}:${selectedAnomaly.date}` : `${ticker}:latest`
  const newsLoading = newsLoadedKey !== selectedNewsKey
  const investigationKey = selectedAnomaly ? `${ticker}:${selectedAnomaly.date}:${interval}` : ''
  const investigationLoading = Boolean(selectedAnomaly) && investigationLoadedKey !== investigationKey
  const visibleTickerOptions = useMemo(() => (
    tickerOptions.some((item) => item.symbol === ticker)
      ? tickerOptions
      : [{ symbol: ticker, name: data?.name || ticker, market: marketFilter }, ...tickerOptions]
  ), [data?.name, marketFilter, ticker, tickerOptions])
  const categories = useMemo(() => [...new Set(anomalyRecords.flatMap((record) => getCategories(record.reason)))], [anomalyRecords])
  const dateBounds = useMemo(() => {
    let from = dateFrom ? toDate(dateFrom) : null
    let to = dateTo ? toDate(dateTo) : null
    if (period !== 'all' && latestDate) { from = getPeriodStart(latestDate, period); to = toDate(latestDate) }
    return { from, to }
  }, [dateFrom, dateTo, latestDate, period])
  const filteredAnomalies = useMemo(() => {
    const query = search.trim().toLowerCase()
    const filtered = anomalyRecords.filter((record) => {
      const matchesSearch = !query || [record.date, record.price, record.dailyReturn, record.volume, record.volumeRatio, record.volatility, record.anomalyScore, record.reason].some((value) => String(value ?? '').toLowerCase().includes(query))
      const matchesCategory = category === 'all' || getCategories(record.reason).includes(category)
      return matchesSearch && matchesCategory && isDateInBounds(record.date, dateBounds)
    })
    return [...filtered].sort((left, right) => {
      const leftValue = sortKey === 'date' ? left.date : Number(left.anomalyScore)
      const rightValue = sortKey === 'date' ? right.date : Number(right.anomalyScore)
      const comparison = sortKey === 'date' ? String(leftValue).localeCompare(String(rightValue)) : leftValue - rightValue
      return sortDirection === 'asc' ? comparison : -comparison
    })
  }, [anomalyRecords, category, dateBounds, search, sortDirection, sortKey])
  const filteredAnomalyDates = useMemo(() => new Set(filteredAnomalies.map((record) => record.date)), [filteredAnomalies])
  const totalPages = Math.max(1, Math.ceil(filteredAnomalies.length / pageSize))
  const currentPage = Math.min(page, totalPages)
  const pagedAnomalies = useMemo(() => filteredAnomalies.slice((currentPage - 1) * pageSize, currentPage * pageSize), [currentPage, filteredAnomalies, pageSize])
  const visibleStockData = useMemo(() => stockData.filter((point) => isDateInBounds(point.date, dateBounds)).map((point) => ({
    ...point,
    anomalyPrice: filteredAnomalyDates.has(point.date) ? point.anomalyPrice : null,
    anomalyDetails: filteredAnomalyDates.has(point.date) ? point.anomalyDetails : null,
  })), [filteredAnomalyDates, stockData, dateBounds])
  const categoryData = useMemo(() => {
    const counts = new Map()
    filteredAnomalies.forEach((record) => getCategories(record.reason).forEach((item) => counts.set(item, (counts.get(item) || 0) + 1)))
    return [...counts.entries()].map(([name, count]) => ({ name, count }))
  }, [filteredAnomalies])
  const timelineData = useMemo(() => {
    const counts = new Map()
    filteredAnomalies.forEach((record) => { const month = record.date.slice(0, 7); counts.set(month, (counts.get(month) || 0) + 1) })
    return [...counts.entries()].sort(([left], [right]) => left.localeCompare(right)).map(([month, count]) => ({ month, count }))
  }, [filteredAnomalies])

  const handleSort = (key) => {
    if (key === sortKey) setSortDirection((current) => (current === 'asc' ? 'desc' : 'asc'))
    else { setSortKey(key); setSortDirection(key === 'date' ? 'desc' : 'asc') }
  }
  const resetFilters = () => {
    setTickerQuery('')
    setTickerSearchOpen(false)
    setMarketFilter('All')
    setTicker('RELIANCE.NS')
    setInterval('1D')
    setDetectionMode('Balanced')
    setSearch('')
    setPeriod('all')
    setDateFrom('')
    setDateTo('')
    setCategory('all')
    setNewsView('Latest')
    setNewsSentiment('All')
    setSelectedAnomaly(null)
    setPage(1)
  }
  const saveAnomalyLabel = (label, anomaly) => {
    const token = window.sessionStorage.getItem('labelToken') || window.prompt('Enter the label access token')
    if (!token) return
    apiClient.post('/anomaly-label', { ticker, interval, timestamp: anomaly.date, label }, { headers: { 'X-Label-Token': token } })
      .then(() => { window.sessionStorage.setItem('labelToken', token); window.alert(`Saved label: ${label}`) })
      .catch((labelError) => {
        window.sessionStorage.removeItem('labelToken')
        window.alert(labelError.response?.data?.detail || 'Unable to save label')
      })
  }
  const scrollToSection = (selector) => document.querySelector(selector)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  const sortIndicator = (key) => key !== sortKey ? '↕' : sortDirection === 'asc' ? '↑' : '↓'

  if (view === 'fundamentals') return <FundamentalAnalysis onBack={() => setView('anomaly')} />
  if (!data && !error) return <div className="loading-screen" role="status"><h2>Loading market data...</h2><p>Fetching {ticker} · {interval} candles...</p><p>The first load can take up to 30 seconds while the server wakes up.</p></div>
  if (!data) return <div className="loading-screen"><h2>Failed to load data</h2><p>{error}</p></div>

  const [exchange] = marketFor(data.stock)

  return (
    <div className="dashboard">
      <aside className="sidebar">
        <h2 className="logo">Fin<span>Guard</span></h2>
        <nav className="working-nav"><button type="button" className="nav-item active" onClick={() => scrollToSection('.topbar')}>Dashboard</button><button type="button" className="nav-item" onClick={() => scrollToSection('.overview')}>Market Overview</button><button type="button" className="nav-item" onClick={() => scrollToSection('.filter-panel')}>Anomaly Detection</button><button type="button" className="nav-item" onClick={() => scrollToSection('.anomaly-section')}>Investigation</button><button type="button" className="nav-item fundamental-nav" onClick={() => setView('fundamentals')}>Fundamental Analysis</button></nav>
      </aside>
      <main className="main-content">
        <header className="topbar"><div><h1>Financial Anomaly Dashboard</h1><p>Market intelligence & anomaly monitoring</p></div><div className="status" role="status"><span className="status-dot" />{marketError ? 'Data unavailable' : 'Data connected'}</div></header>
        {loadedMarketKey !== `${ticker}:${interval}:${detectionMode}` && <div className="market-loading-banner" role="status">Loading {ticker} · {interval} · {detectionMode}…</div>}
        {marketError && <div className="market-error-banner"><strong>Market data unavailable</strong><span>{marketError}. Showing the last available dataset.</span></div>}
        <section className="overview"><h2>Market Overview</h2><p>{data.stock} · {exchange}</p><div className="cards">
          <div className="stat-card"><p>Total Records</p><h2>{data.total_records.toLocaleString('en-IN')}</h2><span>Market data points</span></div>
          <div className="stat-card"><p>Anomalies Detected</p><h2 className="red">{data.total_anomalies}</h2><span>Unusual market events</span></div>
          <div className="stat-card"><p>Normal Records</p><h2 className="green">{data.normal_records.toLocaleString('en-IN')}</h2><span>Normal market behavior</span></div>
          <div className="stat-card"><p>Anomaly Rate</p><h2>{data.anomaly_percentage}%</h2><span>Of total observations</span></div>
        </div></section>

        <section className="filter-panel"><div className="filter-heading"><div><h2>Market terminal controls</h2><p>Search stocks, companies, ETFs and indexes from Yahoo Finance.</p></div><button type="button" className="reset-button" onClick={resetFilters}>Reset filters</button></div><div className="filter-controls">
          <label className="filter-field search-field ticker-search-field"><span>Search ticker / company / index</span><input type="search" value={tickerQuery} onFocus={() => setTickerSearchOpen(Boolean(tickerQuery.trim()))} onChange={(event) => { setTickerQuery(event.target.value); setTickerSearchOpen(true) }} onKeyDown={(event) => { if (event.key === 'Enter') event.preventDefault() }} placeholder="RELIANCE, NVIDIA, NASDAQ..." />
            {tickerSearchOpen && tickerQuery.trim() && <div className="ticker-search-results" role="listbox">
              {tickerSearchLoading ? <div className="ticker-search-state">Searching Yahoo Finance...</div> : tickerSearchError ? <div className="ticker-search-state error">{tickerSearchError}</div> : tickerOptions.length ? <>
                {tickerOptions.slice(0, 8).map((item) => <button type="button" className="ticker-result" key={`${item.symbol}-${item.exchange || ''}`} onMouseDown={(event) => event.preventDefault()} onClick={() => { setTicker(item.symbol); setTickerQuery(''); setTickerSearchOpen(false); setSelectedAnomaly(null) }}><span><strong>{item.symbol}</strong><small>{item.name}</small></span><em>{item.market}</em></button>)}
                <small className="ticker-search-meta">Showing {Math.min(tickerOptions.length, 8)} of {tickerOptions.length} results{tickerSearchProvider ? ` · ${tickerSearchProvider}` : ''}</small>
              </> : <div className="ticker-search-state">No matching stocks found. Try a symbol such as AAPL or TCS.NS.</div>}
            </div>}
          </label>
          <label className="filter-field"><span>Market</span><select value={marketFilter} onChange={(event) => setMarketFilter(event.target.value)}>{marketOptions.map((value) => <option value={value} key={value}>{value}</option>)}</select></label>
          <label className="filter-field"><span>Instrument</span><select value={ticker} onChange={(event) => { setTicker(event.target.value); setSelectedAnomaly(null) }}>{visibleTickerOptions.map((item) => <option value={item.symbol} key={item.symbol}>{item.symbol} — {item.name}</option>)}</select></label>
          <label className="filter-field"><span>Timeframe</span><select value={interval} onChange={(event) => setInterval(event.target.value)}>{INTERVALS.map((value) => <option value={value} key={value}>{value}</option>)}</select></label>
          <label className="filter-field"><span>Detection mode</span><select value={detectionMode} onChange={(event) => setDetectionMode(event.target.value)}><option>Conservative</option><option>Balanced</option><option>Sensitive</option></select></label>
          <label className="filter-field search-field"><span>Search</span><input type="search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Date, score, reason..." /></label>
          <label className="filter-field"><span>Period</span><select value={period} onChange={(event) => { setPeriod(event.target.value); setDateFrom(''); setDateTo('') }}><option value="all">All dates</option>{PERIODS.map((item) => <option value={item.value} key={item.value}>{item.label}</option>)}</select></label>
          <label className="filter-field"><span>Category</span><select value={category} onChange={(event) => setCategory(event.target.value)}><option value="all">All categories</option>{categories.map((item) => <option value={item} key={item}>{item}</option>)}</select></label>
          <label className="filter-field"><span>News view</span><select value={newsView} onChange={(event) => setNewsView(event.target.value)}><option>Latest</option><option>Company News</option><option>Market News</option><option>Historical News</option></select></label>
          <label className="filter-field"><span>From</span><input type="date" value={dateFrom} onChange={(event) => { setDateFrom(event.target.value); setPeriod('custom') }} /></label>
          <label className="filter-field"><span>To</span><input type="date" value={dateTo} onChange={(event) => { setDateTo(event.target.value); setPeriod('custom') }} /></label>
        </div><div className="active-filters"><span className="active-filter-label">Active:</span><span>{period === 'all' && !dateFrom && !dateTo ? 'All dates' : period === 'custom' ? `${dateFrom || 'start'} → ${dateTo || 'latest'}` : PERIODS.find((item) => item.value === period)?.label}</span><span>{category === 'all' ? 'All categories' : category}</span><span>{search ? `Search: ${search}` : 'No search'}</span></div></section>

        <PriceChart data={data} visibleStockData={visibleStockData} onSelect={setSelectedAnomaly} />

        <section className="anomaly-section">
          <div className="anomaly-section-heading"><div><h2>Recent Anomalies</h2><p>Showing {filteredAnomalies.length} of {anomalyRecords.length} detected events</p></div></div>
          <div className="anomaly-table-card">
            {anomalyRecords.length === 0 ? <div className="anomaly-empty-state"><strong>No anomaly records found</strong><span>The API returned no investigation events.</span></div> : filteredAnomalies.length === 0 ? <div className="anomaly-empty-state"><strong>No matching anomalies</strong><span>Try changing the active filters.</span></div> : <div className="anomaly-table-wrapper"><table className="anomaly-table"><thead><tr>
              <th><button type="button" className="sort-button" onClick={() => handleSort('date')}>Date <span>{sortIndicator('date')}</span></button></th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Daily Return</th><th>Volume</th><th>Volume Ratio</th><th>Volatility</th><th><button type="button" className="sort-button" onClick={() => handleSort('anomalyScore')}>Anomaly Score <span>{sortIndicator('anomalyScore')}</span></button></th><th>Investigation Reason</th>
            </tr></thead><tbody>{pagedAnomalies.map((record) => <tr key={`${record.date}-${record.anomalyScore}`} tabIndex={0} onClick={() => setSelectedAnomaly(record)} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') setSelectedAnomaly(record) }}>
              <td className="date-cell">{formatShortDate(record.date)}</td><td>{formatCurrency(record.open)}</td><td>{formatCurrency(record.high)}</td><td>{formatCurrency(record.low)}</td><td>{formatCurrency(record.price)}</td><td>{formatMetric(record.dailyReturn)}%</td><td>{formatMetric(record.volume, 0)}</td><td>{formatMetric(record.volumeRatio)}x</td><td>{formatMetric(record.volatility)}</td><td className="score-cell">{formatMetric(record.anomalyScore, 4)}</td><td className="reason-cell">{record.reason || 'Unusual market activity'}</td>
            </tr>)}</tbody></table></div>}
            {filteredAnomalies.length > 0 && <div className="pagination-controls"><span>Page {currentPage} of {totalPages}</span><label>Rows <select value={pageSize} onChange={(event) => { setPageSize(Number(event.target.value)); setPage(1) }}><option value={10}>10</option><option value={25}>25</option><option value={50}>50</option></select></label><button type="button" disabled={currentPage === 1} onClick={() => setPage((value) => Math.max(1, value - 1))}>Previous</button><button type="button" disabled={currentPage === totalPages} onClick={() => setPage((value) => Math.min(totalPages, value + 1))}>Next</button></div>}
          </div>
        </section>

        <MarketAnalytics visibleStockData={visibleStockData} categoryData={categoryData} timelineData={timelineData} />
        <section className="chart-section candlestick-section"><div className="section-heading"><div><h2>Market Chart</h2><p>{visibleStockData.length} {interval} candles · crosshair, volume and anomaly markers</p></div><span>{ticker}</span></div><div className="stock-chart-container"><div className="chart-info"><h3>{data.name || ticker}</h3><p>Latest Price: {formatCurrency(data.latest_price)}</p></div>{visibleStockData.length ? <CandlestickChart data={visibleStockData} onSelect={setSelectedAnomaly} /> : <div className="chart-empty-state">No market observations match the active filters.</div>}</div></section>
        <section className="news-section"><div className="section-heading"><div><h2>News Intelligence</h2><p>Free provider results for {data.name || ticker}. News is potentially related, not proven causal.</p></div><div className="news-controls"><select value={newsSentiment} onChange={(event) => setNewsSentiment(event.target.value)}><option value="All">All sentiment</option><option value="Positive">Positive</option><option value="Negative">Negative</option><option value="Neutral">Neutral</option></select><button type="button" className="reset-button" onClick={() => setNewsRefresh((value) => value + 1)}>Refresh news</button></div></div>{newsLoading ? <div className="news-state">Loading free news sources...</div> : news.data?.length ? <div className="news-grid">{news.data.map((article) => <a className="news-item" href={article.url} target="_blank" rel="noreferrer" key={`${article.url}-${article.published_at}`}><strong>{article.headline}</strong><span>{article.source || 'News source'} · {article.category} · {article.sentiment} (estimated)</span><small>{article.published_at || 'Publication time unavailable'} · Relevance: {article.relevance_label || 'Medium'}{article.time_difference_hours != null ? ` · ${article.time_difference_hours}h from event` : ''}</small><p>{article.summary || 'Open the article for the full story.'}</p></a>)}</div> : <div className="news-state">{news.message || 'No related news found.'}</div>}</section>
      </main>
      <AnomalyDetailsModal anomaly={selectedAnomaly} stockName={ticker} interval={interval} marketData={stockData} news={news} newsLoading={newsLoading} investigation={investigation} investigationLoading={investigationLoading} onClose={() => setSelectedAnomaly(null)} onLabel={saveAnomalyLabel} />
    </div>
  )
}

export default App
