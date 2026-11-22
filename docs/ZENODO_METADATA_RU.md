# Метаданные Zenodo для выпуска 2.1.0

Сверено с текущим кодом и авторской редакцией статьи 22 ноября 2026 года. Это дополнение к [инструкции PyCharm → GitHub → Zenodo](PYCHARM_ZENODO_RU.md). Файлы `.zenodo.json` и `CITATION.cff` внутри вручную загруженного ZIP не заменяют проверку полей веб-формы: перенесите значения в существующий черновик с DOI **10.5281/zenodo.24439361**.

## Что изменить в существующем черновике

| Поле | Значение / действие |
| --- | --- |
| Resource type | **Software** |
| Title | **Focused laser and finite magnetic-field electron dynamics with radiation reaction** |
| Version | **2.1.0**, без `v` |
| DOI | Сохранить уже зарезервированный **10.5281/zenodo.24439361** в том же черновике. Не вводить его заново как внешний DOI и не резервировать ещё один. |
| Creators | Четыре автора в порядке ниже; сверить все аффилиации и ORCID. |
| Description | Полностью заменить прежний текст рекомендуемым вариантом A ниже, затем добавить абзац финансирования. |
| Additional description | Удалить прежний номер рукописи и утверждение об отсутствии данных/рисунков. Заменить текстом ниже; тип **Technical info**, если он доступен, либо **Other**. |
| Language | English / `eng` |
| Keywords and subjects | radiation reaction; Landau-Lifshitz equation; relativistic electron dynamics; focused laser; light-front momentum; current loop; computational physics |
| License | **MIT License** — согласовано с `LICENSE`, CFF и `pyproject.toml`. Не оставлять лицензию по умолчанию, если она отличается. |
| Publication date | Дата фактического первого выпуска этой версии. Если версия ещё нигде не опубликована — день предстоящей публикации, не дата создания старого черновика. |
| Publisher | Оставить Zenodo; AIP Publishing относится к предполагаемой журнальной публикации, а не к этому программному депозиту. |
| Software → Code repository | `https://github.com/NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics` |
| Programming language | Python, если отдельное поле доступно. |
| Development status | При наличии поля — Alpha, согласованно с classifier в `pyproject.toml`. Проверка конкретных научных сценариев не означает проверки всех возможных режимов. |
| Visibility / files access | Public / Open для этого открытого выпуска. |
| Funding | Полный текст ниже сохранить в Description; структурированные записи добавить только для точно установленных фондов/грантов. |
| Related works | Удалить **Is supplement to → …/tree/v1.0.0**. Правильные варианты приведены отдельно ниже. |
| Files | Один проверенный `focused-rr-2.1.0.zip`, собранный после этих исправлений. Предыдущая локальная сборка 02 содержит прежний вариант описания. |

Zenodo по умолчанию ставит дату создания черновика; для ранее опубликованного материала указывает использовать дату первой публикации. Для нашего ещё не опубликованного выпуска рекомендуется фактический день выхода вместо даты старого черновика. [Zenodo — Publication date](https://help.zenodo.org/docs/deposit/describe-records/publication-date/). Дополнительные описания могут иметь отдельный тип и язык: [Zenodo — Descriptions](https://help.zenodo.org/docs/deposit/describe-records/descriptions/). Один исходный ZIP и тип Software соответствуют [порядку ручного архивирования ПО](https://help.zenodo.org/docs/github/archive-software/manual-upload/).

### Авторы

| Creators: family name, given names | ORCID | Affiliation |
| --- | --- | --- |
| Akintsov, N. S. | 0000-0002-1040-1292 | School of Artificial Intelligence and Computer Science, Nantong University, Nantong 226019, China |
| Nevecheria, A. P. | 0000-0001-6736-4691 | Department of Mathematical and Computer Methods, Kuban State University, Krasnodar 350040, Russia |
| Andreev, S. N. | 0000-0003-3588-2894 | Department of Radiophotonics, Research Center for Telecommunications, Moscow Institute of Physics and Technology (MIPT), Dolgoprudny 141701, Russia |
| Qin, Qing-Hua | 0000-0003-0948-784X | Institute of Advanced Interdisciplinary Technology, Shenzhen MSU-BIT University, Shenzhen 518172, China |

Инициалы соответствуют действующим CFF, JSON и списку авторов статьи. Полные имена, предоставленные авторами: Nikolai S. Akintsov, Artem P. Nevecheria, Stepan N. Andreev, Qing-Hua Qin. Если хотите раскрыть инициалы в записи Zenodo, одновременно согласуйте их в CFF, JSON и `pyproject.toml` до сборки. Контрольные цифры всех четырёх ORCID корректны и значения совпадают между файлами; эта техническая проверка не устанавливает принадлежность профилей. Email в CFF не требуется переносить в публичное описание; адрес для цитирования ПО может отличаться от адреса переписки по статье.

## Description: вариант A, рекомендуемый

Следующие три абзаца соответствуют научной части поля `description` в [`.zenodo.json`](../.zenodo.json). В веб-редактор вставляйте читаемый текст, а не буквальные HTML-теги. После них добавьте абзац финансирования из отдельного блока ниже.

> This Python package accompanies the manuscript *Geometric and radiative changes of electron light-front momentum in a focused laser pulse and the field of a current loop*. It compares single-electron trajectories computed with the Lorentz force and with the full classical Landau–Lifshitz equation. The prescribed fields are a focused Gaussian angular-spectrum laser pulse and the static magnetic field of a thin circular current loop. Plane-wave and uniform magnetic-field controls are also provided.
>
> The code resolves the laser, magnetic and radiation-reaction contributions to changes in light-front momentum. For centered, co-propagating passages without a magnet, it maps the injection energies at which the leading weak-pulse response changes sign. It also compares trajectories at a common laboratory time and at crossings of specified detector planes, and quantifies the errors introduced by near-axis approximations to the loop field. The archive includes Python source, validation scripts, numerical data, figures and instructions for regenerating plots from the archived data or rerunning trajectory calculations.
>
> The simulations treat a single electron in prescribed external fields and apply in the classical regime where photon recoil is negligible. The numerical comparisons refer to the launch conditions, observation times and directed detector crossings specified in the archived data. The model does not include a physical magnet driver or self-consistent plasma feedback.

Название статьи приведено по текущему `main.tex`. Слова «submitted», «accepted» и номер прежней подачи в описание не включены: они требуют подтверждения для этой редакции.

## Description: вариант B, короткий

Если предпочтительнее краткая запись, вместо трёх абзацев варианта A используйте следующий текст. Финансирование добавьте тем же отдельным абзацем. Этот вариант передаёт более короткое содержание `abstract` в CFF; для полного совпадения выбранного описания с JSON замените в нём научную часть перед финальной сборкой.

> Python software for comparing relativistic electron trajectories with and without classical Landau–Lifshitz radiation reaction in a focused laser pulse and the field of a circular current loop. It maps weak-pulse compensation for centered, co-propagating passages without a magnet, compares light-front momentum at specified times and detector planes, and tests near-axis approximations against the full loop field. The archive includes numerical data, figures, validation scripts and reproduction instructions. The model treats a single electron in prescribed external fields within the classical regime where photon recoil is negligible.

## Additional description: текст для вставки

> Software version 2.1.0. The archive contains source code, numerical data, figures, validation scripts, reproduction instructions and a SHA256SUMS.txt manifest. Full trajectory scans and plot regeneration from archived data are separate workflows documented in README.md and docs/EXTENSIONS.md.

Этот текст совпадает с `notes` в `.zenodo.json`. Поле можно оставить пустым, если всё необходимое уже изложено в основном описании; старое Additional description сохранять нельзя. При желании ниже отдельно допишите фактический тег `v2.1.0`, полный SHA коммита и SHA-256 загруженного ZIP после шагов сборки и отправки. Не копируйте контрольную сумму сборки 02 для нового ZIP и не записывайте SHA итогового архива внутрь него самого.

## Финансирование: сохранить полностью

> This work was partially supported by the State Assignment of the Ministry of Science and Higher Education of the Russian Federation (Project No. FZEN-2023-0006), the Nantong Science and Technology Plan Project (Grant Nos. JC2020137 and JC2020138), the Key Research and Development Program of Jiangsu Province of China (Grant No. BE2021013-1), the Natural Science Foundation of Jiangsu Province (Grant No. BK20201438), and in part by the Natural Science Research Project of Jiangsu Provincial Institutions of Higher Education (Grant Nos. 20KJA510002 and 20KJB510010).

Для перечисленных российских и китайских грантов в **Funding** используйте **Add custom**: эти организации не входят в опубликованный Zenodo перечень стандартных фондов. Выберите подтверждённую организацию из ROR и укажите известный номер гранта. Названия программ в абзаце не всегда совпадают с юридическим названием фонда. Если организация недоступна или точное соответствие установить нельзя, не выбирайте похожую запись: полный подтверждённый текст уже остаётся в Description. Не придумывайте DOI/ROR и названия отдельных проектов; необязательные поля названия и URL можно не заполнять. [Правила заполнения Funding](https://help.zenodo.org/docs/deposit/describe-records/funding/).

Проверены все семь номеров: `FZEN-2023-0006`, `JC2020137`, `JC2020138`, `BE2021013-1`, `BK20201438`, `20KJA510002`, `20KJB510010`. Вклады CRediT и отсутствие конфликтов сохранены в README и рукописи; для этой записи не требуется дублировать их в Description. Авторы программы должны оставаться в **Creators**, а не заменяться только списком Contributors.

## Related works: что делать со ссылкой на v1.0.0

Удалите текущую строку **Is supplement to → https://github.com/NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics/tree/v1.0.0**. Она указывает на старый выпуск и утверждает, что нынешний программный депозит служит приложением к нему. Простая замена `v1.0.0` на `v2.1.0` при той же связи проблему смысла не решает.

Для текущего депозита достаточно поля **Software → Code repository** с корневым URL репозитория. Related works можно пока оставить пустым. Дополнительные связи вводите так:

| Назначение | Relation | Identifier | Scheme | Resource type |
| --- | --- | --- | --- | --- |
| Ссылка на точный исходный код после отправки тега | **References** | `https://github.com/NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics/tree/v2.1.0` | URL | Software |
| Код как приложение к текущей статье, когда у неё появится DOI | **Is supplement to** | Реальный DOI именно этой статьи | DOI | Journal article; для препринта — Preprint |

На момент проверки `git ls-remote --tags origin` подтвердил старый тег `v1.0.0`, но не `v2.1.0`. Ссылку на новый тег добавляйте после отправки и проверки в браузере. До этого она только запланирована.

Для этого отобранного архива выбран осторожный вариант **References**: он ссылается на состояние исходного репозитория, но не объявляет оба комплекта тождественными. В репозитории сохраняются исторические исходники, исключённые из научного ZIP. **Is identical to** применим к другому размещению того же ресурса; при желании такую связь можно добавить позднее к прямому URL того же ZIP в GitHub Release после сверки его SHA-256. Для корневого репозитория DataCite также предусматривает **Is version of**, если это отношение доступно в форме; оно не требуется в дополнение к Code repository.

**Is new version of** имеет иной смысл и может использоваться для документирования преемственности с подтверждённым прежним выпуском. Здесь её не добавляют автоматически. Связь программного ZIP со старой статьёй PPCF тоже не заменяет связь с нынешней рукописью. DOI программы нельзя указывать как DOI статьи.

Значения отношений сверены с [официальными определениями DataCite](https://datacite-metadata-schema.readthedocs.io/en/4.6/appendices/appendix-1/relationType/). Выбор References для данного состава файлов — решение по результатам локального аудита, а не универсальное требование Zenodo.

## Почему прежнее описание нельзя оставить

Прежний текст относится к другой научной постановке. Универсальный аттрактор `gamma*=74.3`, PINN, квантово-скорректированный спектр, карты синхронизации и оптимальная кривая соленоида не входят в подтверждённые результаты этого выпуска. Текущая модель остаётся классической; фраза *Beyond the Classical Limit* вводит в заблуждение. Источник конечного магнитного поля — круговая токовая петля. Утверждение о семи рисунках за пять минут и команда `scripts/make_all_figures.py` относятся к старому процессу; в отобранном ZIP этого скрипта нет. Данные и PDF/PNG рисунков теперь включены в архив. Номер `POP26-AR-01032-TR` и статус старой подачи не переносятся автоматически на новую редакцию.

Текущее краткое имя Python-дистрибутива **mre-rr** сохранено ради установки и преемственности репозитория. Импортируемый актуальный модуль — **focused_rr**. Это не требует сохранять прежнее научное описание проекта.

## Что проверено и что остаётся перед публикацией

Согласованы версия, научное название ПО, лицензия, авторский порядок, аффилиации и семь ключевых слов в JSON/CFF/`pyproject.toml`. В CFF сохранён DOI версии. Даты выпуска в CFF ещё нет. ORCID совпадают между файлами и проходят проверку контрольной цифры. Исторические `src/mre_rr`, `scripts/block*.py`, `params.yaml` и старый runner не входят в curated ZIP. Автоматически сформированные `build` и `*.egg-info` также не входят в него и не являются источником актуальных метаданных.

В `.zenodo.json` `notes` теперь содержит описание состава, пригодное для опубликованной записи; оно не хранит статус резервирования DOI. Статус подготовки отдельно указан в README и [протоколе выпуска](AUTHOR_REVISION_RELEASE.md). Ключевое слово `rapidity` убрано из активного `pyproject.toml`. Существующие опубликованные версии, старые ZIP и исторические отчёты не переписывались.

Следуйте шагам 6–12 основной инструкции: коммит → новая сборка/проверка → Push и тег → загрузка в тот же черновик → сверка формы и публикация → GitHub Release. В ещё не опубликованном черновике замените прежний ZIP новым проверенным архивом.

Если запись уже опубликована, её веб-метаданные можно исправить без смены DOI; это не обновляет содержимое ZIP. Для существенных изменений файлов Zenodo рекомендует новую версию. Для небольших исправлений доступно редактирование файлов в первые 30 дней после публикации; такой черновик нужно опубликовать не позднее 45-го дня от первоначальной публикации, DOI сохраняется. После этого окна действуют ограничения Zenodo. [Метаданные опубликованной записи](https://help.zenodo.org/docs/deposit/manage-records/#edit-published-records) · [Исправления файлов после публикации](https://help.zenodo.org/docs/deposit/manage-files/#modify-files-after-publication).

Ни редактирование локальных файлов, ни загрузка ZIP не подтверждают обновление публичной формы сами по себе. При автоматической GitHub-интеграции наличие двух файлов имеет специальное правило: Zenodo использует `.zenodo.json` вместо CFF. [Документация метаданных ПО](https://help.zenodo.org/docs/github/describe-software/). В текущем ручном процессе все поля сверяются явно.
