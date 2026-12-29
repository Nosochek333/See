# Card Screen Vision + Durak AI v0.8.9

Два режима одной программы для локальной игры в «Дурака» без ставок:

- **Vision-only** — распознаёт карты на экране и показывает подписи.
- **Vision + Durak AI** — распознаёт карты, передаёт состояние в исходный Durak Engine v0.1.11 и показывает рекомендуемый ход в отдельном окне слева.

Программа не нажимает кнопки игры и не разыгрывает карты автоматически. Она только наблюдает и показывает подсказку.

## Запуск

Требуется Windows 10/11 и Python 3.13. Распакуй архив в отдельную папку и запусти \`start.bat\`. При необходимости зависимости установятся автоматически.

Изображения обрабатываются локально на компьютере. Снимки экрана не отправляются на сервер.

## Горячие клавиши

- \`F7\` — показать/скрыть окно Durak AI (только в сборке Vision + Durak AI).
- \`F8\` — пауза/продолжить распознавание.
- \`F9\` — сохранить диагностический пакет.
- \`F10\` — показать/скрыть подписи.
- \`F12\` — закрыть программу.

## Сборка Vision-only

Эта сборка работает только как распознаватель. Она показывает найденные карты и козырь на игровом экране. Панель расчёта выключена.

## Сборка Vision + Durak AI

После запуска дождись распознавания стола. Слева откроется панель **DURAK AI**.

1. Проверь распознанную руку и карты на столе.
2. Козырь (ранг и масть) определяется автоматически по открытой карте у колоды и сразу отображается в блоке **КОЗЫРЬ**. Если символы не читаются, панель явно покажет «НЕ РАСПОЗНАН», а не подставит случайную карту.
3. Количество карт соперника не распознаётся и не показывается в панели. Для начальной позиции используется стандартная оценка в 6 карт; дальше движок обновляет состояние по отыгранным картам и подтверждённым событиям раунда.
4. Выбери колоду (24/36/52) и режим — переводной или подкидной.
5. Если знаешь точный остаток колоды, введи его. Пустое поле означает оценку по видимым зонам; она не учитывает неизвестный сброс.
6. Выбери, кто атакует первым, либо оставь «авто» — при наличии однозначного индикатора сайта используется он.
7. Нажми **СФОРМИРОВАТЬ ПОЗИЦИЮ**. В блоке **ЛУЧШИЙ ХОД** появится рекомендация. Если для отбоя движок выбирает козырь, панель отдельно напишет **ЗАЩИТИТЬ КОЗЫРЕМ** и покажет точную карту.

Система следит за новыми картами на столе и изменениями руки. Когда раунд заканчивается, подтверди соответствующее событие кнопкой **БИТО**, **Я ВЗЯЛ** или **СОПЕРНИК ВЗЯЛ**. Это важно: по одному исчезновению карт нельзя надёжно отличить завершённую защиту от взятия стола.

Панель можно перетаскивать за заголовок. Она исключается из захвата экрана, чтобы не распознавать собственные элементы интерфейса.

## Как движок считает

Встроен исходный Durak Engine v0.1.11 из модулей \`engine/\` и \`game/\`: правила подкидного и переводного дурака, оценка атаки/защиты/перевода, вероятность карт в скрытой руке и прогноз возможного ответа соперника. Расчёт вероятностный, а не полный перебор всех партий, поэтому рекомендация не гарантирует выигрыш.

Если остаток колоды неизвестен, оценка выводится из числа карт в видимых зонах и может быть неточной из-за неизвестного сброса. Для точного расчёта укажи остаток вручную.

## Гибридное обновление: распознавание и сопровождение

Контурное сопровождение обновляется на каждом захваченном кадре. Полный детектор запускается сразу после освобождения OCR-потока — без искусственного лимита запусков в секунду. Пока распознаватель занят, хранится только самый свежий кадр. Резкие изменения сцены не вызывают отдельного внеочередного анализа: повторный полный проход и так запускается непрерывно по мере готовности потока. В диагностике F9 отдельно показаны tracking_fps и full_recognition_fps.

## Разделение руки и стола

Детектор веера ищет до шести непересекающихся пар «ранг + масть» в нижней зоне экрана. Найденные карты получают метку `hand`. Полные открытые карты в центральной зоне получают метку `table`. Мыслитель ходов получает эти зоны отдельно; число распознанных карт руки и недостающие карты отражаются в диагностике. Программа не подставляет выдуманные карты, если индекс не удалось прочитать.

## Большой веер и качество распознавания

Детектор веера анализирует индексную область у края карты, а не всю площадь карты. Для наклонённых карт проверяются горизонтальная и вертикальная геометрии пары «ранг + масть».

В целевой игре рука обычно содержит шесть карт. Веерный алгоритм ограничивает итоговое глобальное сопоставление шестью парами, но при плохой видимости может вернуть меньше шести. В таком случае мыслитель показывает предупреждение о неполной руке, а не подставляет отсутствующие карты. Карты из нижней зоны маркируются как `hand`, а открытые карты в центральной зоне — как `table`.
На \`3.jpg\` тесты подтверждают:
- распознавание количества карт соперника отключено; для начальной позиции используется стандартная оценка 6 карт.
- открытый козырь: **король бубен** (ранг около 70%, масть около 65%).

На другом скриншоте масть может быть другой — козырь определяется заново по видимой карте у колоды.

## Диагностика

Нажми \`F9\`. Папка диагностики содержит исходный кадр, маски, кандидатов и JSON с координатами и уверенностью. Для улучшения распознавания веера полезно прислать именно полный пакет F9.

## Проверки

GitHub Actions запускает синтетические сценарии распознавания, тесты контрольных скриншотов, проверку состояния Durak Engine и конвейера кадров при каждом обновлении pull request.

## Структура проекта

```text
assets/
  fonts_custom/   дополнительные локальные шрифты
engine/           распознавание, захват экрана и обработка кадров
game/             правила и состояние партии
screenshots/      контрольные снимки для регрессионных тестов
tests/            автоматические тесты распознавания и движка
main.py           точка входа
config.ini        настройки
start.bat         запуск в Windows
```

Контрольный снимок `screenshots/000.jpg` проверяется автоматически: тест требует распознать все шесть карт руки, включая крайнюю правую даму крестей, и козырь девятку крестей.


## v0.6.0 — stable contour tracking and table overlap recognition

- Optical-flow boxes use forward/backward validation and a multi-point motion consensus to prevent frame-to-frame drift.
- Partially covered table cards are detected from their exposed rank/suit index in a dedicated central ROI, independently from the player's lower hand fan.
- The advisor infers an opponent transfer when a second visible same-rank table card appears while the opponent is defending in transfer mode.
- Recognition confidence percentages are no longer shown beside detected cards or the trump label.
- The Durak AI recommendation panel has a cleaner dark theme, hover feedback, and a subtle animated recommendation accent.


## v0.7.0 — suit validation, zone editor and table flow

- Suit recognition now has a strict red/black ink-family gate. A red symbol can only be classified as hearts/diamonds, and a black symbol as spades/clubs; a blank or colour-ambiguous crop is left unknown instead of being assigned to the opposite colour family.
- The calibrated OCR pipeline is retained for full cards and exposed fan indices. Standard full-card rank tests cover 10 and face cards; very small or hidden corner fragments can still remain ambiguous and should be checked in the zone preview.
- The hand and table are separate editable rectangles. Press **F11** to edit: green is the hand, red is the table; drag a rectangle to move it and drag a corner to resize it. Press F11 again to save to `zones.json`. Saved zones are loaded on the next launch.
- The advisor lists legal attack/defend, transfer, pickup and Bito choices. The Bito button is enabled when all visible attacks have been covered; after confirmation, stale table frames are ignored until the table clears.
- Transfer events appearing together in one screen update are processed as a batch, with a matching-rank transfer card handled before other table changes.


## Профиль нового интерфейса Durak.click

Для текущего проекта используется горизонтальная рука с прямыми картами на тёмном фоне. Зоны по умолчанию задаются в `zones.json`: нижняя центральная полоса — ваша рука, центральная область — карты на столе. Их можно менять клавишей `F11`.

Распознавание карт работает по полным прямоугольникам и по видимым индексам. Поиск индексов больше не требует обнаружения зелёного сукна: для нового интерфейса проверяется граница между светлой поверхностью карты и тёмным фоном.

В центральной части экрана распознаются подсказки интерфейса `Ваш ход!` и `Бейтесь!`, а ниже — наличие синей кнопки `Беру`. Это классификация известных визуальных сигналов, а не произвольное чтение любого текста.

Козырь распознаётся в отдельной области `[trump_detection]` из `config.ini`. Текущая калибровка: `roi_x1 = 0.03`, `roi_y1 = 0.392`, `roi_x2 = 0.08`, `roi_y2 = 0.224`. По сравнению с предыдущей версией обе вертикальные координаты умножены на 1.4, поэтому окно смещено ниже и стало пропорционально выше. Значения Y разрешено задавать в любом порядке — загрузчик сам определяет верхнюю и нижнюю границы. Жёлтая рамка показывает фактическую область поиска.

Для боковой карты ранг распознаётся отдельно с проверкой поворотов 0°, 90°, 180° и 270°. После ориентации ранга масть проверяется по видимой форме: у червей — две округлые верхушки и центральная впадина; у крестей — один выраженный центральный лепесток и два меньших боковых; у пик и бубен — целый угловой треугольный знак, а цвет определяет чёрную или красную группу. Треугольник, обрезанный самой областью поиска, не принимается. Если видимых признаков недостаточно, масть остаётся нераспознанной вместо угадывания. Для Durak.click сначала анализируется только настроенное окно `[trump_detection]`; старый поиск по синей колоде не может подменить результат, если в настроенном окне уже видна карта.

Три эталонных кадра Durak.click находятся в `tests/fixtures/durak_click/` и проверяются отдельными регрессионными тестами.


Три исторических кадра Durak.click отдельно проверяют распознавание боковой карты на своей прежней позиции. Отдельный тест проверяет, что поставляемый `config.ini` и значения по умолчанию действительно применяют новое окно `x: 0.03–0.08`, `y: 0.224–0.392`.


## v0.8.7 — lowered trump search window

По журналу запуска теперь явно записывается путь к `config.ini`, нормализованное активное окно козыря и состояние резервного поиска. Это позволяет сразу проверить, что программа читает нужный конфигурационный файл.


## v0.8.7 — partial trump recognition and dark-deck ROI

The configured Durak.click ROI is authoritative. When template pairing cannot identify the rank and suit together, the detector now uses the partial-shape classifier; this fallback is no longer calculated and then discarded. The red heart contour accepts the close two-lobe shape visible on the half-covered sideways card. The face-presence threshold is reduced so a narrow exposed paper area can still be analysed. The unrelated legacy blue-deck detector is not used as a fallback for the dark Durak.click deck.




## v0.8.9 — stable live recognition

- Skip the expensive hand-index recovery pass when all six hand cards are already recognized from their full card faces. This avoids redundant OCR and prevents weaker edge fragments from replacing correct full-card labels.
- Require stronger suit-template confidence for the exposed trump; weak candidates remain unknown instead of being passed into the rules engine.
- A rejected visual play is remembered for the current game position, so the same invalid event is not retried and logged on every tracked frame.

## v0.8.8 — exposed trump face segmentation

- The Durak.click trump detector now builds an interior mask from the largest visible light card-face region instead of dilating the white-paper mask into nearby dark deck artwork. This keeps a partially exposed suit pip separate from the deck border.
- Partial triangular pips are accepted at a smaller local-area threshold when their contour, solidity, aspect ratio and fill ratio are distinctive. Ambiguous fragments remain unclassified.
- A strong partial-shape result now takes precedence over a weaker template pair, preventing a clipped spade from being mislabeled as a club.
- Added a regression fixture taken from the user's 0.8.7 diagnostic ROI. It verifies the exposed **K♠** at 90° without changing the configured ROI.
