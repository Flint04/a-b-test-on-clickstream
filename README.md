# A/B-тест чекаута в e-commerce — Мобильные vs Десктоп

> Анализ кликстрима: 408 тыс. событий в 14,8 тыс. покупательных сессий.  
> Сравнение опыта оформления заказа на мобильных устройствах и десктопе:  
> провалы платежей, длительность сессии, эффективность воронки.  
> Дополнительно: анализ iOS vs Android.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Kaggle](https://img.shields.io/badge/Data-Kaggle_Real-blue?logo=kaggle)
![Events](https://img.shields.io/badge/Events-408K+-green)

**Данные**: реальный кликстрим e-commerce (408 837 событий, 14 879 сессий)

---

## Бизнес-вопрос

Есть ли разница в **опыте оформления заказа** между мобильными и десктопными пользователями? В частности:

- У десктопных пользователей **больше провалов платежей**?
- Менее ли **эффективна воронка чекаута** на десктопе?
- На что стоит направить приоритет улучшений UX — на мобильные устройства или десктоп?

## Датасет

| Столбец         | Описание                              |
|-----------------|---------------------------------------|
| SESSION_ID      | Уникальный идентификатор сессии       |
| TIMESTAMP       | Время события                         |
| PAGE_NAME       | Название страницы (18 уникальных: home, search, product, cart, checkout, order-complete и др.) |
| BROWSER_FAMILY  | Семейство браузера (Safari, Chrome, Android и т.д.) |
| OS_FAMILY       | Операционная система (iOS, Android, Windows, Mac OS X) |
| DEVICE_FAMILY   | Семейство устройства (iPhone, iPad, Samsung, Other) |
| CITY            | Город пользователя                    |

408 837 событий → 14 879 покупательных сессий → создано 15+ признаков на уровне сессии.

## Анализ

### Созданные признаки (на сессию):

- `n_pages`, `duration_min`, `unique_pages`
- `payment_failed` (бинарный)
- `cart_to_order_steps` (трение в чекауте)
- `searched`, `platform`, `hour`, `dow`

### Статистические тесты:

- Z-тест (пропорции) + хи-квадрат для payment failures
- Welch's t-тест + Mann-Whitney для непрерывных метрик
- Бутстрэп (10K) для непараметрических доверительных интервалов
- Cohen's h / Cohen's d для размера эффекта

## Быстрый старт

```bash
pip install pandas numpy matplotlib seaborn scipy
python src/01_ab_test.py
clickstream-ab/
├── data/clickstream.csv          # 408K событий
├── src/01_ab_test.py             # полный анализ
├── output/
│   ├── plots/                    # 3 визуализации
│   └── session_features.csv      # 14.8K сессий с признаками
├── requirements.txt
└── README.md