/* eslint-disable react-hooks/set-state-in-effect */
import { useEffect, useMemo, useState } from 'react'
import { apiClient } from './api/client'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

const LABELS = { roe: 'ROE', roa: 'ROA', gross_margin: 'Gross margin', operating_margin: 'Operating margin', net_profit_margin: 'Net margin', debt_to_equity: 'Debt / equity', current_ratio: 'Current ratio', quick_ratio: 'Quick ratio', interest_coverage: 'Interest coverage', operating_cash_flow: 'Operating cash flow', free_cash_flow: 'Free cash flow', pe: 'P/E', forward_pe: 'Forward P/E', pb: 'P/B', peg: 'PEG', ev_ebitda: 'EV / EBITDA', dividend_yield: 'Dividend yield' }
const percentKeys = new Set(['roe', 'roa', 'gross_margin', 'operating_margin', 'net_profit_margin', 'dividend_yield'])
const fmt = (value, key) => value == null ? 'N/A' : `${Number(value * (percentKeys.has(key) ? 100 : 1)).toLocaleString('en-IN', { maximumFractionDigits: 2 })}${percentKeys.has(key) ? '%' : ''}`

const RATIO_GUIDE = [
  ['ROE', 'Company shareholder ke capital se kitna profit bana rahi hai. Sustainable high ROE long term compounding ko support karta hai; sirf debt ki wajah se high ROE misleading ho sakta hai.'],
  ['ROA', 'Company apne total assets se kitna profit generate karti hai. Low ROA ka matlab assets efficiently use nahi ho rahe, jis se long-term profit growth slow ho sakti hai.'],
  ['Gross margin', 'Revenue me se direct cost nikalne ke baad bacha margin. Higher/stable margin pricing power dikhata hai; girta margin future profit ko pressure karta hai.'],
  ['Operating margin', 'Core business ki efficiency. Margin expansion se same revenue par zyada operating profit milta hai; decline operating weakness ka signal hai.'],
  ['Net margin', 'Final revenue ka kitna hissa net profit banta hai. Low margin me chhota cost/revenue shock bhi profit ko sharply reduce kar sakta hai.'],
  ['Debt / equity', 'Debt ka equity ke comparison me level. High debt interest burden aur downturn losses badha sakta hai; moderate debt financial resilience deta hai.'],
  ['Current ratio', 'Short-term assets se short-term liabilities cover karne ki ability. Low ratio liquidity stress aur refinancing risk badhata hai.'],
  ['Quick ratio', 'Inventory beche bina near-term obligations pay karne ki ability. Current ratio se zyada conservative liquidity check hai.'],
  ['Interest coverage', 'Operating profit se interest kitni baar cover hota hai. Low coverage me interest rates ya profit decline se net profit jaldi hit ho sakta hai.'],
  ['Operating cash flow', 'Business operations se actual cash. Positive cash flow debt repayment, dividends aur reinvestment ko support karta hai; negative cash flow long-term warning hai.'],
  ['Free cash flow', 'Operations ke baad capex ke liye cash bachne par banta hai. Positive FCF shareholders return aur growth investments ke options badhata hai.'],
  ['P/E, Forward P/E, PEG', 'Market profit/growth ke liye kitna pay kar raha hai. High multiples me earnings miss hone par valuation compression se share loss ho sakta hai.'],
  ['P/B, EV/EBITDA', 'Business value ko book value/operating cash earnings ke against compare karte hain. Sector peers ke bina inhe standalone cheap/expensive nahi maana chahiye.'],
  ['Dividend yield', 'Share price ke comparison me cash dividend. Stable dividend income de sakta hai, lekin high yield kabhi-kabhi falling price ya unsustainable payout ka signal hota hai.'],
]
const compact = (value) => value == null ? '' : new Intl.NumberFormat('en-IN', { notation: 'compact', maximumFractionDigits: 1 }).format(Number(value))

function MetricCard({ label, value, tone }) { return <div className={`fund-card ${tone || ''}`}><span>{label}</span><strong>{value == null ? 'N/A' : value}</strong></div> }
function Section({ title, children, note }) { return <section className="fund-section"><div className="fund-section-heading"><div><h2>{title}</h2>{note && <p>{note}</p>}</div></div>{children}</section> }

export default function FundamentalAnalysis({ onBack }) {
  const [ticker, setTicker] = useState('RELIANCE.NS')
  const [query, setQuery] = useState('')
  const [suggestions, setSuggestions] = useState([])
  const [company, setCompany] = useState(null)
  const [ratios, setRatios] = useState(null)
  const [financials, setFinancials] = useState(null)
  const [analysis, setAnalysis] = useState(null)
  const [peers, setPeers] = useState(null)
  const [valuation, setValuation] = useState(null)
  const [news, setNews] = useState(null)
  const [period, setPeriod] = useState('annual')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!query.trim()) { setSuggestions([]); return undefined }
    const timer = setTimeout(() => apiClient.get('/fundamentals/search', { params: { q: query } }).then((r) => setSuggestions(r.data.data || [])).catch(() => setSuggestions([])), 250)
    return () => clearTimeout(timer)
  }, [query])

  useEffect(() => {
    let active = true
    setLoading(true); setError('')
    Promise.allSettled([
      apiClient.get('/fundamentals/company', { params: { ticker } }),
      apiClient.get('/fundamentals/ratios', { params: { ticker } }),
      apiClient.get('/fundamentals/financials', { params: { ticker, period } }),
      apiClient.get('/fundamentals/analysis', { params: { ticker } }),
      apiClient.get('/fundamentals/peers', { params: { ticker } }),
      apiClient.get('/fundamentals/valuation', { params: { ticker } }),
      apiClient.get('/news', { params: { ticker, window_days: 7, sentiment: 'All' } }),
    ]).then((results) => {
      if (!active) return
      // One failed request must not hide the others, or leave the previous ticker's numbers on screen.
      const setters = [setCompany, setRatios, setFinancials, setAnalysis, setPeers, setValuation, setNews]
      results.forEach((result, index) => setters[index](result.status === 'fulfilled' ? result.value.data : null))
      const names = ['company profile', 'ratios', 'statements', 'analysis', 'peers', 'valuation', 'news']
      const failed = names.filter((_, index) => results[index].status === 'rejected')
      if (failed.length) setError(`Unavailable for ${ticker}: ${failed.join(', ')}.`)
      setLoading(false)
    })
    return () => { active = false }
  }, [ticker, period])

  const incomeTrend = useMemo(() => (financials?.income_statement || []).slice().reverse().map((row) => ({ period: row.period_end?.slice(0, 4), revenue: row['Total Revenue'], profit: row['Net Income'] })), [financials])
  const newsSummary = useMemo(() => {
    const items = news?.data || []
    const counts = items.reduce((acc, item) => { const sentiment = item.sentiment || 'Neutral'; acc[sentiment] = (acc[sentiment] || 0) + 1; return acc }, {})
    const positive = counts.Positive || 0; const negative = counts.Negative || 0
    return { counts, label: positive > negative ? 'Mostly positive' : negative > positive ? 'Mostly negative' : 'Mixed / neutral', tone: positive > negative ? 'positive' : negative > positive ? 'negative' : 'neutral' }
  }, [news])
  const selectTicker = (value) => { setTicker(value); setQuery(''); setSuggestions([]) }
  if (loading && !company) return <div className="loading-screen"><h2>Loading fundamental research...</h2><p>Fetching reported data for {ticker}.</p></div>

  return <div className="fundamental-page">
    <header className="fund-topbar"><div><button className="fund-back" onClick={onBack}>← Anomaly dashboard</button><p className="eyebrow">Fundamental analysis</p><h1>Research terminal</h1><p>Long-term and medium-term company research. Not investment advice.</p></div><div className="fund-status">{loading ? 'Refreshing…' : 'Data ready'}</div></header>
    <div className="fund-search"><label>Search company or ticker<input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="RELIANCE.NS, AAPL, Infosys…" /></label>{suggestions.length > 0 && <div className="fund-suggestions">{suggestions.map((item) => <button key={item.ticker} onClick={() => selectTicker(item.ticker)}><strong>{item.ticker}</strong><span>{item.name} · {item.market}</span></button>)}</div>}<label className="fund-period">Statements<select value={period} onChange={(e) => setPeriod(e.target.value)}><option value="annual">Annual</option><option value="quarterly">Quarterly</option></select></label></div>
    {error && <div className="fund-error">{error}</div>}
    {company && <><section className="fund-company"><div><p className="eyebrow">{company.ticker}</p><h2>{company.name}</h2><p>{company.sector || 'Sector unavailable'} · {company.industry || 'Industry unavailable'}</p></div><div className="fund-price"><span>Current price</span><strong>{company.price == null ? 'N/A' : `${company.currency || ''} ${company.price.toLocaleString('en-IN')}`}</strong><small>Source: {company.source} · {company.last_updated?.slice(0, 10)}</small></div></section>
      <div className="fund-score-grid">{['profitability', 'growth', 'financial_health', 'valuation', 'overall'].map((key) => <MetricCard key={key} label={`${key.replace('_', ' ')} score`} value={analysis?.scores?.[key] == null ? 'Insufficient Data' : `${analysis.scores[key]}/100`} tone={key === 'overall' ? 'accent' : ''} />)}</div>
      <Section title="Company overview" note="Reported company profile and market data."><div className="fund-overview-grid">{[['Market cap', company.market_cap], ['52-week high', company['52_week_high']], ['52-week low', company['52_week_low']], ['Shares outstanding', company.shares_outstanding]].map(([label, value]) => <MetricCard key={label} label={label} value={value == null ? 'N/A' : Number(value).toLocaleString('en-IN', { maximumFractionDigits: 2, ...((label === 'Market cap' || label === 'Shares outstanding') && { notation: 'compact' }) })} />)}<p className="fund-summary">{company.summary || 'Business summary unavailable from the data provider.'}</p></div></Section>
      <Section title="Financial performance" note={`${period} statements · reported values only`}><div className="fund-chart">{incomeTrend.length ? <ResponsiveContainer width="100%" height={260}><LineChart data={incomeTrend}><XAxis dataKey="period" stroke="#8792a5" /><YAxis stroke="#8792a5" tickFormatter={compact} /><Tooltip formatter={(value) => compact(value)} /><Line dataKey="revenue" name="Revenue" stroke="#38bdf8" dot={false} /><Line dataKey="profit" name="Net income" stroke="#50d49a" dot={false} /></LineChart></ResponsiveContainer> : <div className="fund-empty">Financial statements unavailable.</div>}</div><div className="fund-table-wrap"><table className="fund-table"><thead><tr><th>Period</th><th>Revenue</th><th>Net income</th><th>Operating income</th></tr></thead><tbody>{(financials?.income_statement || []).slice(0, 6).map((row) => <tr key={row.period_end}><td>{row.period_end}</td><td>{row['Total Revenue'] == null ? 'N/A' : compact(row['Total Revenue'])}</td><td>{row['Net Income'] == null ? 'N/A' : compact(row['Net Income'])}</td><td>{row['Operating Income'] == null ? 'N/A' : compact(row['Operating Income'])}</td></tr>)}</tbody></table></div></Section>
      <Section title="Financial ratios" note="N/A means the provider did not report enough reliable data."><div className="fund-ratio-grid">{Object.entries(ratios?.values || {}).map(([key, value]) => <div className="fund-ratio" key={key}><span>{LABELS[key] || key}</span><strong>{fmt(value, key)}</strong></div>)}</div></Section>
      <Section title="Valuation analysis" note="Relative multiples are not standalone fair-value estimates."><div className="fund-callout"><strong>DCF estimate: {valuation?.estimate?.estimated_range ? `${valuation.estimate.estimated_range[0]} – ${valuation.estimate.estimated_range[1]}` : 'Insufficient Data'}</strong><p>{valuation?.message || 'Estimated intrinsic value is withheld until sufficient cash-flow history supports transparent assumptions.'}</p>{valuation?.estimate?.assumptions && <small>Assumptions: {valuation.estimate.assumptions.growth_rate * 100}% growth · {valuation.estimate.assumptions.discount_rate * 100}% discount · {valuation.estimate.assumptions.terminal_growth * 100}% terminal growth · {valuation.estimate.assumptions.projection_years} years</small>}</div><div className="fund-ratio-grid">{['pe', 'forward_pe', 'pb', 'peg', 'ev_ebitda', 'dividend_yield'].map((key) => <div className="fund-ratio" key={key}><span>{LABELS[key]}</span><strong>{fmt(ratios?.values?.[key], key)}</strong></div>)}</div></Section>
      <Section title="Peer comparison" note="Peer set is provider-derived and may be incomplete."><div className="fund-table-wrap"><table className="fund-table"><thead><tr><th>Ticker</th><th>P/E</th><th>P/B</th><th>ROE</th><th>Op. margin</th><th>Debt / equity</th></tr></thead><tbody>{(peers?.peers || []).map((row) => <tr key={row.ticker}><td><strong>{row.ticker}</strong></td><td>{fmt(row.pe)}</td><td>{fmt(row.pb)}</td><td>{fmt(row.roe, 'roe')}</td><td>{fmt(row.operating_margin, 'operating_margin')}</td><td>{fmt(row.debt_to_equity)}</td></tr>)}</tbody></table></div></Section>
      <Section title="Risk analysis, news & research summary"><div className="fund-risk-grid"><div><h3>Warning signals</h3>{analysis?.warnings?.length ? analysis.warnings.map((item) => <p className="risk-item" key={item}>⚠ {item}</p>) : <p className="fund-muted">No warning signal was identified from available metrics.</p>}<h3 className="fund-subheading">Recent news sentiment</h3><p className={`news-sentiment ${newsSummary.tone}`}><strong>{newsSummary.label}</strong> · Positive {newsSummary.counts.Positive || 0} · Negative {newsSummary.counts.Negative || 0} · Neutral {newsSummary.counts.Neutral || 0}</p>{news?.data?.slice(0, 5).map((item) => <a className="fund-news-item" key={`${item.url}-${item.published_at}`} href={item.url} target="_blank" rel="noreferrer"><strong>{item.headline}</strong><span>{item.source} · {item.sentiment} · {item.published_at?.slice(0, 10)}</span></a>)}</div><div><h3>Research view: {analysis?.research_view || 'Insufficient Data'}</h3><p className="fund-muted">This is a research classification, not a Buy/Sell recommendation.</p><p><strong>Bull case:</strong> {analysis?.summary?.bull_case}</p><p><strong>Bear case:</strong> {analysis?.summary?.bear_case}</p><p><strong>Neutral case:</strong> {analysis?.summary?.neutral_case}</p></div></div><p className="fund-method">{analysis?.methodology}</p></Section>
      <Section title="Long-term profit / loss impact" note="Ratios ko isolated signal nahi, trend aur industry peers ke context me dekhein."><div className="fund-impact-grid">{RATIO_GUIDE.map(([title, explanation]) => <article className="fund-impact" key={title}><h3>{title}</h3><p>{explanation}</p></article>)}</div><div className="fund-longterm-note"><strong>Practical conclusion:</strong> Long term me shareholder return generally teen cheezon se drive hota hai: earnings/profit growth, cash-flow quality, aur valuation paid. Strong business bhi poor investment ban sakta hai agar price bahut high ho; weak cash flow, rising debt ya falling margins future losses ka risk badhate hain.</div></Section>
    </>}
  </div>
}
