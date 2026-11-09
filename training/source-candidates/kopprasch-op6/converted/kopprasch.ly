\version "2.24.0"

\include "kopp01.lyi"
\include "kopp02.lyi"
\include "kopp03.lyi"
\include "kopp04.lyi"
\include "kopp05.lyi"
\include "kopp06.lyi"
\include "kopp07.lyi"
\include "kopp08.lyi"
\include "kopp09.lyi"
\include "kopp10.lyi"
\include "kopp11.lyi"
\include "kopp12.lyi"
\include "kopp13.lyi"
\include "kopp14.lyi"
\include "kopp15.lyi"
\include "kopp16.lyi"
\include "kopp17.lyi"
\include "kopp18.lyi"
\include "kopp19.lyi"
\include "kopp20.lyi"
\include "kopp21.lyi"
\include "kopp22.lyi"
\include "kopp23.lyi"
\include "kopp24.lyi"
\include "kopp25.lyi"
\include "kopp26.lyi"
\include "kopp27.lyi"
\include "kopp28.lyi"
\include "kopp29.lyi"
\include "kopp30.lyi"
\include "kopp31.lyi"
\include "kopp32.lyi"
\include "kopp33.lyi"
\include "kopp34.lyi"
\include "kopp35.lyi"
\include "kopp36.lyi"
\include "kopp37.lyi"
\include "kopp38.lyi"
\include "kopp39.lyi"
\include "kopp40.lyi"
\include "kopp41.lyi"
\include "kopp42.lyi"
\include "kopp43.lyi"
\include "kopp44.lyi"
\include "kopp45.lyi"
\include "kopp46.lyi"
\include "kopp47.lyi"
\include "kopp48.lyi"
\include "kopp49.lyi"
\include "kopp50.lyi"
\include "kopp51.lyi"
\include "kopp52.lyi"
\include "kopp53.lyi"
\include "kopp54.lyi"
\include "kopp55.lyi"
\include "kopp56.lyi"
\include "kopp57.lyi"
\include "kopp58.lyi"
\include "kopp59.lyi"
\include "kopp60.lyi"

#(set-global-staff-size 18)

\paper
{
  #(define page-breaking ly:minimal-breaking)
  %#(define page-breaking ly:page-turn-breaking)

  %Doesn't play nicely with minimal-breaking
  %ragged-last-bottom = ##f
}

\book
{
  \header
  {
    title = "60 Studies for Low Horn"
    composer = "Georg Kopprasch"
    copyright = "Creative Commons Attribution-ShareAlike 3.0"
    maintainer = "Jay Anderson"
    mutopiatitle = "60 Studies for Low Horn"
    mutopiacomposer = "KoppraschG"
    mutopiaopus = "Op.6"
    mutopiainstrument = "Horn"
    mutopiastyle = "Classical"
    maintainerEmail = "horndude77@gmail.com"
    maintainerWeb = "http://open-scores.sourceforge.net/"
    lastupdated = "2007/Dec/04"
    source = "B&H c 5407, d 5407. 1832/1833"
 footer = "Mutopia-2007/12/08-1186"
 tagline = \markup { \override #'(box-padding . 1.0) \override #'(baseline-skip . 2.7) \box \center-column { \small \line { Sheet music from \with-url "http://www.MutopiaProject.org" \line { \teeny www. \hspace #-1.0 MutopiaProject \hspace #-1.0 \teeny .org \hspace #0.5 } • \hspace #0.5 \italic Free to download, with the \italic freedom to distribute, modify and perform. } \line { \small \line { Typeset using \with-url "http://www.LilyPond.org" \line { \teeny www. \hspace #-1.0 LilyPond \hspace #-1.0 \teeny .org } by \maintainer \hspace #-1.0 . \hspace #0.5 Copyright © 2007. \hspace #0.5 Reference: \footer } } \line { \teeny \line { Licensed under the Creative Commons Attribution-ShareAlike 3.0 (Unported) License, for details see: \hspace #-0.5 \with-url "http://creativecommons.org/licenses/by-sa/3.0" http://creativecommons.org/licenses/by-sa/3.0 } } } }
  }
  %Junk midi file inorder to get correct numeric suffix.
  \score
  {
    \new Staff { r4 }
    \midi { }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.1. Moderato}}
      \koppOne
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.2. Moderato}}
      \koppTwo
    }
    \layout { }
    \midi
    {
      \tempo 2 = 72
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.3. \line {Poco Allegro}}}
      \koppThree
    }
    \layout
    {
      indent = 2.0\cm
    }
    \midi
    {
      \tempo 4 = 72
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.4. Allegro}}
      \koppFour
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    \with
    {
      fontSize = #-3
      \override StaffSymbol.staff-space = #(magstep -3)
    }
    {
      \koppFourArticulations
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold {No.5.}}
      \koppFive
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.6. Allegro vivace}}
      \koppSix
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    \with
    {
      fontSize = #-3
      \override StaffSymbol.staff-space = #(magstep -3)
    }
    {
      \koppSixArticulations
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.7. Adagio}}
      \koppSeven
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.8. Allegro}}
      \koppEight
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    \with
    {
      fontSize = #-3
      \override StaffSymbol.staff-space = #(magstep -3)
    }
    {
      \koppEightArticulations
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.9. Tempo Giusto}}
      \koppNine
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.10. Allegro vivace}}
      \koppTen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    \with
    {
      fontSize = #-3
      \override StaffSymbol.staff-space = #(magstep -3)
    }
    {
      \koppTenArticulations
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.11. Maestoso}}
      \koppEleven
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.12. Allegro Moderato}}
      \koppTwelve
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    \with
    {
      fontSize = #-3
      \override StaffSymbol.staff-space = #(magstep -3)
    }
    {
      \koppTwelveArticulations
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.13. Allegro}}
      \koppThirteen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 96
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.14. Allegro vivace}}
      \koppFourteen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.15. Adagio}}
      \koppFifteen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.16. Moderato}}
      \koppSixteen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.17. Allegro molto}}
      \koppSeventeen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.18. Vivace}}
      \koppEighteen
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.19. Allegro}}
      \koppNineteen
    }
    \layout { }
    \midi
    {
      \tempo 4. = 48
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.20. Moderato risoluto}}
      \koppTwenty
    }
    \layout { }
    \midi
    {
      \tempo 4 = 80
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.21. Allegro vivace}}
      \koppTwentyOne
    }
    \layout { }
    \midi
    {
      \tempo 4 = 100
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.22. Adagio espressivo}}
      \koppTwentyTwo
    }
    \layout { }
    \midi
    {
      \tempo 8 = 100
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.23. Moderato}}
      \koppTwentyThree
    }
    \layout { }
    \midi
    {
      \tempo 4 = 100
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.24. Allegro risoluto}}
      \koppTwentyFour
    }
    \layout { }
    \midi
    {
      \tempo 4 = 72
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.25. Andantino}}
      \koppTwentyFive
    }
    \layout { }
    \midi
    {
      \tempo 8 = 220
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.26. Allegro vivace}}
      \koppTwentySix
    }
    \layout { }
    \midi
    {
      \tempo 4 = 96
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.27. Allegro}}
      \koppTwentySeven
    }
    \layout { }
    \midi
    {
      \tempo 4 = 92
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.28. Maestoso}}
      \koppTwentyEight
    }
    \layout { }
    \midi
    {
      \tempo 4 = 72
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.29. Andante}}
      \koppTwentyNine
    }
    \layout { }
    \midi
    {
      \tempo 4 = 60
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.30. Presto}}
      \koppThirty
    }
    \layout { }
    \midi
    {
      \tempo 4 = 60
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.31. Allegro moderato}}
      \koppThirtyOne
    }
    \layout { }
    \midi
    {
      \tempo 4 = 80
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.32. Moderato}}
      \koppThirtyTwo
    }
    \layout { }
    \midi
    {
      \tempo 4 = 60
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.33. Adagio}}
      \koppThirtyThree
    }
    \layout { }
    \midi
    {
      \tempo 4 = 60
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.34. Allegro}}
      \koppThirtyFour
    }
    \layout { }
    \midi
    {
      \tempo 4 = 80
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.35. Allegro}}
      \koppThirtyFive
    }
    \layout { }
    \midi
    {
      \tempo 4 = 60
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.36. Allegro}}
      \koppThirtySix
    }
    \layout { }
    \midi
    {
      \tempo 4 = 72
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    \with
    {
      fontSize = #-3
      \override StaffSymbol.staff-space = #(magstep -3)
    }
    {
      \koppThirtySixArticulations
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.37. Allegro}}
      \koppThirtySeven
    }
    \layout { }
    \midi
    {
      \tempo 4 = 60
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.38. Presto}}
      \koppThirtyEight
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.39. Allegro molto.}}
      \koppThirtyNine
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.40. Presto}}
      \koppForty
    }
    \layout { }
    \midi
    {
      \tempo 8 = 220
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      %This make is less readable
      %\accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.41. Allegro moderato.}}
      \koppFortyOne
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.42. Allegro moderato.}}
      \koppFortyTwo
    }
    \layout { }
    \midi
    {
      \tempo 4 = 92
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.43. Allegretto.}}
      \koppFortyThree
    }
    \layout { }
    \midi
    {
      \tempo 4. = 80
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.44. Allegro.}}
      \koppFortyFour
    }
    \layout { }
    \midi
    {
      \tempo 4 = 92
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.45. Allegro vivace}}
      \koppFourtyFive
    }
    \layout { }
    \midi
    {
      \tempo 2 = 72
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.46. Adagio con espressione.}}
      \koppFortySix
    }
    \layout { }
    \midi
    {
      \tempo 4 = 52
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.47. Moderato.}}
      \koppFortySeven
    }
    \layout { }
    \midi
    {
      \tempo 4 = 52
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.48. Allegro Moderato.}}
      \koppFortyEight
    }
    \layout { }
    \midi
    {
      \tempo 4 = 96
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.49. Adagio.}}
      \koppFortyNine
    }
    \layout { }
    \midi
    {
      \tempo 4 = 52
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.50. Presto}}
      \koppFifty
    }
    \layout { }
    \midi
    {
      \tempo 4 = 116
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      %\accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.51. Moderato}}
      \koppFiftyOne
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.52. Allegro vivace.}}
      \koppFiftyTwo
    }
    \layout { }
    \midi
    {
      \tempo 4 = 100
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.53. Largo.}}
      \koppFiftyThree
    }
    \layout { }
    \midi
    {
      \tempo 4 = 52
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.54. Allegro con spirito.}}
      \koppFiftyFour
    }
    \layout { }
    \midi
    {
      \tempo 4 = 92
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.55. Largo.}}
      \koppFiftyFive
    }
    \layout { }
    \midi
    {
      \tempo 4 = 52
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.56. Moderato.}}
      \koppFiftySix
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.57. Moderato.}}
      \koppFiftySeven
    }
    \layout { }
    \midi
    {
      \tempo 4 = 88
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.58. Allegro.}}
      \koppFiftyEight
    }
    \layout { }
    \midi
    {
      \tempo 4 = 92
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.59. Larghetto.}}
      \koppFiftyNine
    }
    \layout { }
    \midi
    {
      \tempo 4 = 48
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
  \score
  {
    \new Staff
    {
      \accidentalStyle modern
      \set Staff.instrumentName = \markup{\bold \center-column {No.60. Moderato.}}
      \koppSixty
    }
    \layout { }
    \midi
    {
      \tempo 4 = 80
      \context
      {
        \Voice
        \remove "Dynamic_performer"
      }
    }
  }
}

