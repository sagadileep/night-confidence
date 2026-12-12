"""How early must the warning come? Warning distance needed to stop before a hazard, by speed.

distance = v * (t_system + t_driver) + v^2 / (2 * a)

  t_system : time for the car to confirm the object and show the warning (0.3 s: a few frames + display)
  t_driver : time from warning to braking. 2.5 s is the road-design value meant to cover most
             drivers, older drivers included (AASHTO "Green Book" stopping sight distance).
             1.5 s is a typical alert driver who expects something.
  a        : braking. 3.4 m/s^2 = firm but controlled braking, usable on wet roads (the AASHTO design value).
             6.0 m/s^2 = hard emergency braking on a wet road. 8.0 m/s^2 = full ABS braking, dry road.

The product target is the first case (older driver, firm braking, wet road): the warning must come
early enough that the driver can stop calmly, not in a panic stop.

usage: python eval/alarm_distance.py [--json out.json] [--plot out.png]
"""
import json, sys

T_SYSTEM = 0.3
CASES = [  # label, driver reaction s, braking m/s^2
    ('Target: older driver, calm braking (2.5 s, 3.4 m/s²)', 2.5, 3.4),
    ('Older driver, hard braking on wet road (2.5 s, 6 m/s²)', 2.5, 6.0),
    ('Alert driver, full braking on dry road (1.5 s, 8 m/s²)', 1.5, 8.0),
]
SPEEDS = [50, 70, 80, 100, 110, 120, 130]


def need(kmh, t_driver, a, t_system=T_SYSTEM):
    v = kmh / 3.6
    return v * (t_system + t_driver) + v * v / (2 * a)


if __name__ == '__main__':
    res = {lab: {k: round(need(k, t, a)) for k in SPEEDS} for lab, t, a in CASES}
    print('speed  ' + '  '.join(f'{k:>5d}' for k in SPEEDS) + '  km/h')
    for lab, r in res.items():
        print(f'{lab}\n       ' + '  '.join(f'{r[k]:5d}' for k in SPEEDS) + '  m')
    if '--json' in sys.argv:
        json.dump(dict(t_system=T_SYSTEM, cases=[dict(label=l, t_driver=t, decel=a) for l, t, a in CASES], metres=res),
                  open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
