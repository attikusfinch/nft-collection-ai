// Models before SCF6 have no edition ledger. The empty struct occupies no
// bits, which leaves the stored layout of those collections unchanged.
struct Taken {}
fun isTaken(_taken:Taken,_attrs:int):bool {return false;}
fun claim(mutate _taken:Taken,_request:int):int {return -1;}
