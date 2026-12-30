import { useEffect, useRef, useState } from 'react'
import { numInput } from './shared'
import { TermHelp } from './TermHelp'

/** Slider + OpenRocket tarzi duzenlenebilir deger kutusu.
 *
 *  Deger kutusuna tiklayip yazip Enter/blur ile commit edilir; deger
 *  sayisal kutu fiziksel tasarim zarfini zorla dayatmaz; [min, max]
 *  araligi yalnizca slider gezinme kilavuzudur. Yazarken ham metin yerel tutulur
 *  (NumField ile ayni desen), boylece '0.', '-' gibi ara yazimlar
 *  silinmez; disaridan deger degisirse (slider surukleme) metin hizalanir. */
export function Slider({
  label, value, min, max, step, decimals, unit, onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  decimals: number
  unit?: string
  onChange: (v: number) => void
}) {
  const [text, setText] = useState(value.toFixed(decimals))
  const focused = useRef(false)

  useEffect(() => {
    if (!focused.current) setText(value.toFixed(decimals))
  }, [value, decimals])

  const commit = (raw: string) => {
    const v = numInput(raw)
    if (v !== null) {
      const snapped = Number(v.toFixed(decimals))
      if (snapped !== value) onChange(snapped)
      setText(snapped.toFixed(decimals))
      return
    }
    setText(value.toFixed(decimals))
  }

  const outOfGuide = value < min || value > max
  const rangeValue = Math.min(max, Math.max(min, value))

  return (
    <label className="slider">
      <span className="slider-head">
        <span>{label} <TermHelp term={label}/></span>
        <span className="slider-val">
          <input
            className={`slider-num${outOfGuide ? ' out-of-guide' : ''}`}
            type="number"
            step={step}
            value={text}
            title="Tıkla ve yaz; Enter/blur ile uygula (aralığa kenetlenir)"
            onFocus={() => { focused.current = true }}
            onChange={(e) => {
              const raw = e.target.value
              setText(raw)
              const v = numInput(raw)
              if (v !== null) onChange(Number(v.toFixed(decimals)))
            }}
            onBlur={(e) => {
              focused.current = false
              commit(e.target.value)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur()
              if (e.key === 'Escape') {
                setText(value.toFixed(decimals))
                e.currentTarget.blur()
              }
            }}
          />
          {unit && <em className="slider-unit">{unit}</em>}
        </span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={rangeValue}
        aria-label={`${label} hizli ayari`}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {outOfGuide && <small className="slider-guide-note">slider kilavuzunun disinda</small>}
    </label>
  )
}

export function Row({ label, value, badge }: { label: string; value: string; badge?: 'ok' | 'warn' | 'bad' }) {
  return (
    <div className={`row${badge ? ` row-${badge}` : ''}`}>
      <span>{label} <TermHelp term={label}/></span>
      <b>{value}</b>
    </div>
  )
}

/** Kontrollu sayi kutusu. Ham metin yerel tutulur; boylece '-', '0.', '1e'
 *  gibi ara yazimlar ve negatif degerler klavyeyle rahat girilir. React
 *  kontrollu input'ta her tus vurusundan sonra DOM'u value prop'una geri
 *  yazdigi icin dogrudan sayi state'i baglamak eksi isaretini siliyordu.
 *  Disariya yalnizca gecerli sayilar commit edilir; blur'da kutu disaridaki
 *  gercek degerle hizalanir. */
export function NumField({
  value, onCommit, emptyMeansNull = false,
  step, min, max, placeholder, title,
}: {
  /** gosterilecek deger; null → bos kutu */
  value: number | null
  /** gecerli sayi her tus vurusunda; bos kutu → emptyMeansNull ise null */
  onCommit: (v: number | null) => void
  /** bos kutu anlamli mi (or. "override yok"): '' → null commit edilir */
  emptyMeansNull?: boolean
  step?: number
  min?: number
  max?: number
  placeholder?: string
  title?: string
}) {
  const [text, setText] = useState(value == null ? '' : String(value))
  const focused = useRef(false)

  useEffect(() => {
    if (!focused.current) setText(value == null ? '' : String(value))
  }, [value])

  return (
    <input
      className={`num-field${value !== null && ((min !== undefined && value < min) || (max !== undefined && value > max)) ? ' out-of-guide' : ''}`}
      type="number"
      step={step}
      placeholder={placeholder}
      title={title ?? 'Serbest sayi girisi; fiziksel uygunluk uyarisi ayri gosterilir.'}
      value={text}
      onFocus={() => { focused.current = true }}
      onChange={(e) => {
        const raw = e.target.value
        setText(raw)
        const v = numInput(raw)
        if (v !== null) onCommit(v)
        else if (emptyMeansNull && raw.trim() === '') onCommit(null)
      }}
      onBlur={() => {
        focused.current = false
        setText(value == null ? '' : String(value))
      }}
    />
  )
}
