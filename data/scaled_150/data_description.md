# Dataset Description

This dataset is synthetic and anonymized. Teacher names are display labels only; no real personal data is included.

## Counts

| Entity | Count |
| :--- | ---: |
| Courses | 158 |
| Sections | 24 |
| Teachers | 54 |
| Rooms | 20 |
| Lecture rooms | 12 |
| Labs | 8 |
| Offerings | 158 |
| Student demands | 12 |

## Weekly geometry

- Teaching days: Mon, Tue, Wed, Thu, Fri
- Periods per day: 6
- Total weekly slots: 30
- Friday break slots (flat): [27]
- Friday break is hard: False
- Reserved blocks (flat): []

## Utilisation

| Metric | Value |
| :--- | ---: |
| Lecture demand (slots) | 339 |
| Lab demand (slots) | 91 |
| Lecture supply (slots) | 360 |
| Lab supply (slots) | 240 |
| Lecture utilisation | 94.2% |
| Lab utilisation | 37.9% |
| Overall utilisation | 71.7% |

## Files

| File | Contents |
| :--- | :--- |
| `config.json` | Slot structure, break windows and objective weights |
| `courses.csv` | Course catalogue, credit hours and session patterns |
| `sections.csv` | Student batches and sizes |
| `teachers.csv` | Anonymized faculty, rank, employment and load limits |
| `teacher_availability.csv` | Explicit blocked/preferred/avoid slots |
| `rooms.csv` | Lecture halls and labs with capacities |
| `offerings.csv` | Weekly course-section-teacher assignments |
| `student_demands.csv` | Optional soft-constraint requests (S10) |

## Schema

| File | Fields |
| :--- | :--- |
| `config.json` | `days`, `slots_per_day`, `slot_labels`, `friday_break_slots`, `friday_break_is_hard`, `reserved_blocks`, `weights`, `hard_weight` |
| `courses.csv` | `course_id`, `title`, `credit_hours`, `type`, `weekly_contact_slots`, `session_pattern`, `is_elective`, `elective_group` |
| `sections.csv` | `section_id`, `program`, `semester`, `size`, `home_building` |
| `teachers.csv` | `teacher_id`, `name`, `rank`, `employment`, `max_daily_slots`, `max_weekly_slots` |
| `teacher_availability.csv` | `teacher_id`, `day`, `slot`, `status` (`blocked`, `available`, `preferred`, `avoid`) |
| `rooms.csv` | `room_id`, `type`, `capacity`, `building`, `closed_slots` |
| `offerings.csv` | `offering_id`, `course_id`, `section_ids`, `teacher_id` |
| `student_demands.csv` | `demand_id`, `section_id`, `rule_type`, `target_day`, `weight` |

Semicolon-separated list fields (`section_ids`, `closed_slots`) use `;` as the separator.

## Notes

- Missing availability rows mean `available` by default.
- A shared elective is represented by one offering with several section ids; its audience is the sum of those section sizes.
- A 3-credit lab uses the session pattern `3`, which Spec 2 expands into one event of duration 3.
